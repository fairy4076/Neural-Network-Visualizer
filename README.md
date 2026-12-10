# Neural-Network-Visualizer

Interactive web visualization for a compact multi-layer perceptron (`784 → 32 → 16 → 10`, 25,834 parameters, **97.90% MNIST test accuracy**) trained on the MNIST handwritten digit dataset.

Runs 100% client-side in vanilla JavaScript and HTML5 Canvas with zero build tools or external dependencies.

## Features

- **Interactive Drawing Pad:** Draw digits (`0–9`) with adjustable brush radius, erase mode, and optional MNIST-style bounding-box + center-of-mass normalization.
- **Real MNIST Samples:** Load real MNIST test digits (`0–9` or random) directly onto the pad and inspect the exact `28×28` normalized model input.
- **Live Network Architecture Canvas:** Visualizes all layers (`28×28 Input → 32 Hidden 1 → 16 Hidden 2 → 10 Output`), positive/negative weighted connections, edge cutoff slider, and animated forward-pass signal pulses.
- **Neuron Inspector & Receptive Fields:** Hover or click any neuron in Hidden 1, Hidden 2, or Output to view its `28×28` learned weight sensitivity map, bias, pre-activation $z$, activation $a$, and strongest incoming connections.
- **Live Telemetry:** Real-time Softmax probability bars and clickable Hidden Layer 1 & 2 ReLU activation strips.

## Quick Start

### Option 1: Open directly in your browser
Open `index.html` in any modern browser.

### Option 2: Serve locally
```bash
python3 -m http.server 8000
```
Then visit `http://localhost:8000`.

## Project Structure

```text
├── index.html               # 3-column workbench layout
├── styles.css               # Dark UI theme and responsive layout
├── src/
│   ├── mlp.js               # Forward-pass inference, preprocessing & receptive fields
│   ├── visualizer.js        # Interactive 2D canvas network & pulse animation
│   ├── app.js               # Drawing pad, telemetry bars & inspector controller
│   ├── model_weights.js     # Pretrained 784->32->16->10 weights (97.90% test acc)
│   └── sample_digits.js     # 30 real MNIST test digit samples (3 per digit)
└── training/
    ├── download_mnist.sh    # Downloads & unpacks official MNIST IDX files
    └── train_mlp.c          # Standalone C11 Adam trainer with shift augmentation
```

## Retraining the Model (Optional)

If you want to retrain the MLP from scratch on MNIST:
```bash
bash training/download_mnist.sh
gcc -std=c11 -O3 -Wall -Wextra -Werror training/train_mlp.c -o training/train_mlp -lm
./training/train_mlp
```
This trains for 25 epochs on all 60,000 MNIST training images, evaluates on all 10,000 test images, and regenerates `src/model_weights.js` and `src/sample_digits.js`.
