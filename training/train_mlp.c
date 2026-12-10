#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define IN_DIM 784
#define H1_DIM 32
#define H2_DIM 16
#define OUT_DIM 10

#define TRAIN_N 60000
#define TEST_N 10000
#define BATCH_SIZE 64
#define EPOCHS 25

static uint32_t read_be32(FILE *f) {
    uint8_t b[4];
    if (fread(b, 1, 4, f) != 4) {
        fprintf(stderr, "Failed reading header\n");
        exit(1);
    }
    return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | (uint32_t)b[3];
}

static uint8_t *load_images(const char *path, int expected_n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    uint32_t magic = read_be32(f);
    uint32_t n = read_be32(f);
    uint32_t rows = read_be32(f);
    uint32_t cols = read_be32(f);
    if (magic != 2051 || (int)n != expected_n || rows != 28 || cols != 28) {
        fprintf(stderr, "Invalid image file %s\n", path);
        exit(1);
    }
    uint8_t *buf = malloc((size_t)n * IN_DIM);
    if (!buf || fread(buf, 1, (size_t)n * IN_DIM, f) != (size_t)n * IN_DIM) {
        fprintf(stderr, "Failed reading images %s\n", path);
        exit(1);
    }
    fclose(f);
    return buf;
}

static uint8_t *load_labels(const char *path, int expected_n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    uint32_t magic = read_be32(f);
    uint32_t n = read_be32(f);
    if (magic != 2049 || (int)n != expected_n) {
        fprintf(stderr, "Invalid label file %s\n", path);
        exit(1);
    }
    uint8_t *buf = malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "Failed reading labels %s\n", path);
        exit(1);
    }
    fclose(f);
    return buf;
}

static double rand_uniform(void) {
    return (rand() + 1.0) / (RAND_MAX + 2.0);
}

static double rand_normal(void) {
    double u1 = rand_uniform();
    double u2 = rand_uniform();
    return sqrt(-2.0 * log(u1)) * cos(2.0 * 3.14159265358979323846 * u2);
}

typedef struct {
    double W1[H1_DIM][IN_DIM], b1[H1_DIM];
    double W2[H2_DIM][H1_DIM], b2[H2_DIM];
    double W3[OUT_DIM][H2_DIM], b3[OUT_DIM];
} MLP;

typedef struct {
    MLP m;
    MLP v;
    int t;
} AdamState;

static void init_mlp(MLP *net) {
    memset(net, 0, sizeof(*net));
    double s1 = sqrt(2.0 / IN_DIM);
    double s2 = sqrt(2.0 / H1_DIM);
    double s3 = sqrt(2.0 / H2_DIM);
    for (int i = 0; i < H1_DIM; i++)
        for (int j = 0; j < IN_DIM; j++)
            net->W1[i][j] = rand_normal() * s1;
    for (int i = 0; i < H2_DIM; i++)
        for (int j = 0; j < H1_DIM; j++)
            net->W2[i][j] = rand_normal() * s2;
    for (int i = 0; i < OUT_DIM; i++)
        for (int j = 0; j < H2_DIM; j++)
            net->W3[i][j] = rand_normal() * s3;
}

static void forward_sample(const MLP *net, const double x[IN_DIM],
                           double z1[H1_DIM], double a1[H1_DIM],
                           double z2[H2_DIM], double a2[H2_DIM],
                           double probs[OUT_DIM]) {
    for (int i = 0; i < H1_DIM; i++) {
        double sum = net->b1[i];
        for (int j = 0; j < IN_DIM; j++) sum += net->W1[i][j] * x[j];
        z1[i] = sum;
        a1[i] = sum > 0.0 ? sum : 0.0;
    }
    for (int i = 0; i < H2_DIM; i++) {
        double sum = net->b2[i];
        for (int j = 0; j < H1_DIM; j++) sum += net->W2[i][j] * a1[j];
        z2[i] = sum;
        a2[i] = sum > 0.0 ? sum : 0.0;
    }
    double max_z = -1e30;
    double z3[OUT_DIM];
    for (int i = 0; i < OUT_DIM; i++) {
        double sum = net->b3[i];
        for (int j = 0; j < H2_DIM; j++) sum += net->W3[i][j] * a2[j];
        z3[i] = sum;
        if (sum > max_z) max_z = sum;
    }
    double exp_sum = 0.0;
    for (int i = 0; i < OUT_DIM; i++) {
        probs[i] = exp(z3[i] - max_z);
        exp_sum += probs[i];
    }
    for (int i = 0; i < OUT_DIM; i++) probs[i] /= exp_sum;
}

static double evaluate(const MLP *net, const uint8_t *imgs, const uint8_t *lbls, int n) {
    int correct = 0;
    double x[IN_DIM], z1[H1_DIM], a1[H1_DIM], z2[H2_DIM], a2[H2_DIM], probs[OUT_DIM];
    for (int idx = 0; idx < n; idx++) {
        const uint8_t *im = imgs + (size_t)idx * IN_DIM;
        for (int j = 0; j < IN_DIM; j++) x[j] = im[j] / 255.0;
        forward_sample(net, x, z1, a1, z2, a2, probs);
        int pred = 0;
        for (int c = 1; c < OUT_DIM; c++) {
            if (probs[c] > probs[pred]) pred = c;
        }
        if (pred == lbls[idx]) correct++;
    }
    return 100.0 * (double)correct / (double)n;
}

static void adam_update_arr(double *w, double *g, double *m, double *v, int len,
                            double lr, double wd, double b1_corr, double b2_corr) {
    const double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
    for (int i = 0; i < len; i++) {
        double grad = g[i] + wd * w[i];
        m[i] = beta1 * m[i] + (1.0 - beta1) * grad;
        v[i] = beta2 * v[i] + (1.0 - beta2) * grad * grad;
        double mhat = m[i] / b1_corr;
        double vhat = v[i] / b2_corr;
        w[i] -= lr * mhat / (sqrt(vhat) + eps);
    }
}

static void write_float_array(FILE *f, const double *arr, int n) {
    fprintf(f, "[");
    for (int i = 0; i < n; i++) {
        if (i > 0) fprintf(f, ",");
        fprintf(f, "%.4f", arr[i]);
    }
    fprintf(f, "]");
}

static void write_matrix(FILE *f, const double *mat, int rows, int cols) {
    fprintf(f, "[\n");
    for (int r = 0; r < rows; r++) {
        fprintf(f, "    ");
        write_float_array(f, mat + r * cols, cols);
        if (r + 1 < rows) fprintf(f, ",");
        fprintf(f, "\n");
    }
    fprintf(f, "  ]");
}

static void export_weights_js(const MLP *net, double test_acc, const char *out_path) {
    FILE *f = fopen(out_path, "w");
    if (!f) { perror(out_path); exit(1); }
    fprintf(f, "// Auto-generated compact MNIST MLP weights (784 -> 32 -> 16 -> 10)\n");
    fprintf(f, "window.MNIST_MODEL = {\n");
    fprintf(f, "  architecture: [%d, %d, %d, %d],\n", IN_DIM, H1_DIM, H2_DIM, OUT_DIM);
    fprintf(f, "  testAccuracy: %.2f,\n", test_acc);
    fprintf(f, "  parameters: %d,\n", (IN_DIM * H1_DIM + H1_DIM) + (H1_DIM * H2_DIM + H2_DIM) + (H2_DIM * OUT_DIM + OUT_DIM));
    fprintf(f, "  W1: "); write_matrix(f, &net->W1[0][0], H1_DIM, IN_DIM); fprintf(f, ",\n");
    fprintf(f, "  b1: "); write_float_array(f, net->b1, H1_DIM); fprintf(f, ",\n");
    fprintf(f, "  W2: "); write_matrix(f, &net->W2[0][0], H2_DIM, H1_DIM); fprintf(f, ",\n");
    fprintf(f, "  b2: "); write_float_array(f, net->b2, H2_DIM); fprintf(f, ",\n");
    fprintf(f, "  W3: "); write_matrix(f, &net->W3[0][0], OUT_DIM, H2_DIM); fprintf(f, ",\n");
    fprintf(f, "  b3: "); write_float_array(f, net->b3, OUT_DIM); fprintf(f, "\n");
    fprintf(f, "};\n");
    fclose(f);
}

static void export_samples_js(const uint8_t *test_imgs, const uint8_t *test_lbls, const char *out_path) {
    FILE *f = fopen(out_path, "w");
    if (!f) { perror(out_path); exit(1); }
    fprintf(f, "// Real MNIST test digits (3 samples per digit 0-9)\n");
    fprintf(f, "window.MNIST_SAMPLES = [\n");
    int counts[10] = {0};
    int total = 0;
    for (int idx = 0; idx < TEST_N && total < 30; idx++) {
        int d = test_lbls[idx];
        if (counts[d] >= 3) continue;
        counts[d]++;
        total++;
        fprintf(f, "  { label: %d, pixels: [", d);
        const uint8_t *im = test_imgs + (size_t)idx * IN_DIM;
        for (int j = 0; j < IN_DIM; j++) {
            if (j > 0) fprintf(f, ",");
            fprintf(f, "%u", im[j]);
        }
        fprintf(f, "] }%s\n", (total < 30) ? "," : "");
    }
    fprintf(f, "];\n");
    fclose(f);
}

int main(void) {
    srand(42);
    uint8_t *train_imgs = load_images("training/data/train-images-idx3-ubyte", TRAIN_N);
    uint8_t *train_lbls = load_labels("training/data/train-labels-idx1-ubyte", TRAIN_N);
    uint8_t *test_imgs = load_images("training/data/t10k-images-idx3-ubyte", TEST_N);
    uint8_t *test_lbls = load_labels("training/data/t10k-labels-idx1-ubyte", TEST_N);

    MLP *net = calloc(1, sizeof(MLP));
    MLP *best_net = calloc(1, sizeof(MLP));
    MLP *grads = calloc(1, sizeof(MLP));
    AdamState *adam = calloc(1, sizeof(AdamState));
    int *perm = malloc(sizeof(int) * TRAIN_N);
    for (int i = 0; i < TRAIN_N; i++) perm[i] = i;

    init_mlp(net);
    double best_acc = 0.0;

    for (int epoch = 1; epoch <= EPOCHS; epoch++) {
        // Shuffle training indices
        for (int i = TRAIN_N - 1; i > 0; i--) {
            int j = rand() % (i + 1);
            int tmp = perm[i];
            perm[i] = perm[j];
            perm[j] = tmp;
        }

        double progress = (double)(epoch - 1) / (double)EPOCHS;
        double lr = 0.0025 * 0.5 * (1.0 + cos(3.14159265358979323846 * progress));
        if (lr < 0.0002) lr = 0.0002;

        double epoch_loss = 0.0;
        for (int start = 0; start < TRAIN_N; start += BATCH_SIZE) {
            int end = start + BATCH_SIZE;
            if (end > TRAIN_N) end = TRAIN_N;
            int bs = end - start;
            memset(grads, 0, sizeof(MLP));

            for (int bi = start; bi < end; bi++) {
                int idx = perm[bi];
                const uint8_t *im = train_imgs + (size_t)idx * IN_DIM;
                int lbl = train_lbls[idx];

                // 50% subtle 1px shift augmentation for better hand-drawn generalization
                int dx = 0, dy = 0;
                if ((rand() & 1) == 0) {
                    dx = (rand() % 3) - 1;
                    dy = (rand() % 3) - 1;
                }
                double x[IN_DIM];
                for (int r = 0; r < 28; r++) {
                    for (int c = 0; c < 28; c++) {
                        int sr = r - dy, sc = c - dx;
                        x[r * 28 + c] = (sr >= 0 && sr < 28 && sc >= 0 && sc < 28)
                                            ? (im[sr * 28 + sc] / 255.0)
                                            : 0.0;
                    }
                }

                double z1[H1_DIM], a1[H1_DIM], z2[H2_DIM], a2[H2_DIM], probs[OUT_DIM];
                forward_sample(net, x, z1, a1, z2, a2, probs);

                double p_lbl = probs[lbl] > 1e-12 ? probs[lbl] : 1e-12;
                epoch_loss -= log(p_lbl);

                double dz3[OUT_DIM];
                for (int i = 0; i < OUT_DIM; i++) {
                    dz3[i] = probs[i] - (i == lbl ? 1.0 : 0.0);
                    grads->b3[i] += dz3[i];
                    for (int j = 0; j < H2_DIM; j++) {
                        grads->W3[i][j] += dz3[i] * a2[j];
                    }
                }

                double dz2[H2_DIM] = {0};
                for (int j = 0; j < H2_DIM; j++) {
                    double s = 0.0;
                    for (int i = 0; i < OUT_DIM; i++) s += net->W3[i][j] * dz3[i];
                    dz2[j] = (z2[j] > 0.0) ? s : 0.0;
                    grads->b2[j] += dz2[j];
                    for (int k = 0; k < H1_DIM; k++) {
                        grads->W2[j][k] += dz2[j] * a1[k];
                    }
                }

                for (int k = 0; k < H1_DIM; k++) {
                    double s = 0.0;
                    for (int j = 0; j < H2_DIM; j++) s += net->W2[j][k] * dz2[j];
                    double dz1 = (z1[k] > 0.0) ? s : 0.0;
                    grads->b1[k] += dz1;
                    for (int m = 0; m < IN_DIM; m++) {
                        grads->W1[k][m] += dz1 * x[m];
                    }
                }
            }

            double inv_bs = 1.0 / (double)bs;
            for (int i = 0; i < H1_DIM; i++) {
                grads->b1[i] *= inv_bs;
                for (int j = 0; j < IN_DIM; j++) grads->W1[i][j] *= inv_bs;
            }
            for (int i = 0; i < H2_DIM; i++) {
                grads->b2[i] *= inv_bs;
                for (int j = 0; j < H1_DIM; j++) grads->W2[i][j] *= inv_bs;
            }
            for (int i = 0; i < OUT_DIM; i++) {
                grads->b3[i] *= inv_bs;
                for (int j = 0; j < H2_DIM; j++) grads->W3[i][j] *= inv_bs;
            }

            adam->t++;
            double b1_corr = 1.0 - pow(0.9, adam->t);
            double b2_corr = 1.0 - pow(0.999, adam->t);

            adam_update_arr(&net->W1[0][0], &grads->W1[0][0], &adam->m.W1[0][0], &adam->v.W1[0][0], H1_DIM * IN_DIM, lr, 1e-4, b1_corr, b2_corr);
            adam_update_arr(net->b1, grads->b1, adam->m.b1, adam->v.b1, H1_DIM, lr, 0.0, b1_corr, b2_corr);
            adam_update_arr(&net->W2[0][0], &grads->W2[0][0], &adam->m.W2[0][0], &adam->v.W2[0][0], H2_DIM * H1_DIM, lr, 1e-4, b1_corr, b2_corr);
            adam_update_arr(net->b2, grads->b2, adam->m.b2, adam->v.b2, H2_DIM, lr, 0.0, b1_corr, b2_corr);
            adam_update_arr(&net->W3[0][0], &grads->W3[0][0], &adam->m.W3[0][0], &adam->v.W3[0][0], OUT_DIM * H2_DIM, lr, 1e-4, b1_corr, b2_corr);
            adam_update_arr(net->b3, grads->b3, adam->m.b3, adam->v.b3, OUT_DIM, lr, 0.0, b1_corr, b2_corr);
        }

        double acc = evaluate(net, test_imgs, test_lbls, TEST_N);
        printf("Epoch %2d/%d | lr=%.5f | train_loss=%.4f | test_acc=%.2f%%\n",
               epoch, EPOCHS, lr, epoch_loss / TRAIN_N, acc);
        fflush(stdout);
        if (acc > best_acc) {
            best_acc = acc;
            memcpy(best_net, net, sizeof(MLP));
        }
    }

    printf("Best test accuracy: %.2f%%\n", best_acc);
    export_weights_js(best_net, best_acc, "src/model_weights.js");
    export_samples_js(test_imgs, test_lbls, "src/sample_digits.js");

    free(train_imgs); free(train_lbls); free(test_imgs); free(test_lbls);
    free(net); free(best_net); free(grads); free(adam); free(perm);
    return 0;
}
