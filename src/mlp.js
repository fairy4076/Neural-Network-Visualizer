/**
 * Compact Multi-Layer Perceptron (784 -> 32 -> 16 -> 10) inference and
 * MNIST-style image preprocessing utilities.
 */
(function (global) {
  "use strict";

  function relu(x) {
    return x > 0 ? x : 0;
  }

  function softmax(logits) {
    let maxVal = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxVal) maxVal = logits[i];
    }
    const exps = new Float32Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      const e = Math.exp(logits[i] - maxVal);
      exps[i] = e;
      sum += e;
    }
    for (let i = 0; i < logits.length; i++) {
      exps[i] /= sum;
    }
    return exps;
  }

  /**
   * Downsamples an RGBA canvas image (e.g., 280x280) to 28x28 grayscale [0..1].
   * When autoCenter is true, applies MNIST-style bounding-box crop + 20x20
   * aspect-preserving resize + center-of-mass translation into 28x28.
   */
  function preprocessCanvas(imageData, srcW, srcH, autoCenter) {
    const raw = new Float32Array(28 * 28);
    const scaleX = srcW / 28;
    const scaleY = srcH / 28;

    let maxInk = 0;
    for (let gy = 0; gy < 28; gy++) {
      const y0 = Math.floor(gy * scaleY);
      const y1 = Math.min(srcH, Math.ceil((gy + 1) * scaleY));
      for (let gx = 0; gx < 28; gx++) {
        const x0 = Math.floor(gx * scaleX);
        const x1 = Math.min(srcW, Math.ceil((gx + 1) * scaleX));
        let sum = 0;
        let cnt = 0;
        for (let y = y0; y < y1; y++) {
          for (let x = x0; x < x1; x++) {
            const idx = (y * srcW + x) * 4;
            // White ink on black background
            sum += (imageData.data[idx] + imageData.data[idx + 1] + imageData.data[idx + 2]) / (3 * 255);
            cnt++;
          }
        }
        const v = cnt > 0 ? sum / cnt : 0;
        raw[gy * 28 + gx] = v;
        if (v > maxInk) maxInk = v;
      }
    }

    if (maxInk < 0.02) {
      return raw;
    }

    if (!autoCenter) {
      return raw;
    }

    // Bounding box of active ink
    let minX = 28, maxX = -1, minY = 28, maxY = -1;
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        if (raw[y * 28 + x] > 0.05) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (maxX < minX || maxY < minY) return raw;

    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    const targetBox = 20;
    const factor = targetBox / Math.max(bw, bh);
    const newW = Math.max(1, Math.round(bw * factor));
    const newH = Math.max(1, Math.round(bh * factor));

    const scaled = new Float32Array(28 * 28);
    const ox = Math.floor((28 - newW) / 2);
    const oy = Math.floor((28 - newH) / 2);

    // Bilinear resize into centered 20x20 region
    for (let ty = 0; ty < newH; ty++) {
      const sy = minY + (ty + 0.5) * (bh / newH) - 0.5;
      const y0 = Math.max(0, Math.min(27, Math.floor(sy)));
      const y1 = Math.max(0, Math.min(27, y0 + 1));
      const fy = Math.max(0, Math.min(1, sy - y0));
      for (let tx = 0; tx < newW; tx++) {
        const sx = minX + (tx + 0.5) * (bw / newW) - 0.5;
        const x0 = Math.max(0, Math.min(27, Math.floor(sx)));
        const x1 = Math.max(0, Math.min(27, x0 + 1));
        const fx = Math.max(0, Math.min(1, sx - x0));

        const v00 = raw[y0 * 28 + x0];
        const v10 = raw[y0 * 28 + x1];
        const v01 = raw[y1 * 28 + x0];
        const v11 = raw[y1 * 28 + x1];
        const val = (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;

        const dx = ox + tx;
        const dy = oy + ty;
        if (dx >= 0 && dx < 28 && dy >= 0 && dy < 28) {
          scaled[dy * 28 + dx] = Math.min(1, val * 1.15);
        }
      }
    }

    // Center-of-mass shift to (13.5, 13.5)
    let mass = 0, cx = 0, cy = 0;
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const v = scaled[y * 28 + x];
        mass += v;
        cx += x * v;
        cy += y * v;
      }
    }
    if (mass <= 0) return scaled;

    const shiftX = Math.round(13.5 - cx / mass);
    const shiftY = Math.round(13.5 - cy / mass);
    const centered = new Float32Array(28 * 28);
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const sx = x - shiftX;
        const sy = y - shiftY;
        if (sx >= 0 && sx < 28 && sy >= 0 && sy < 28) {
          centered[y * 28 + x] = scaled[sy * 28 + sx];
        }
      }
    }
    return centered;
  }

  class CompactMLP {
    constructor(modelData) {
      this.model = modelData;
      this.inDim = modelData.architecture[0];
      this.h1Dim = modelData.architecture[1];
      this.h2Dim = modelData.architecture[2];
      this.outDim = modelData.architecture[3];
    }

    forward(input784) {
      const { W1, b1, W2, b2, W3, b3 } = this.model;
      const z1 = new Float32Array(this.h1Dim);
      const a1 = new Float32Array(this.h1Dim);
      for (let i = 0; i < this.h1Dim; i++) {
        let sum = b1[i];
        const row = W1[i];
        for (let j = 0; j < this.inDim; j++) {
          sum += row[j] * input784[j];
        }
        z1[i] = sum;
        a1[i] = relu(sum);
      }

      const z2 = new Float32Array(this.h2Dim);
      const a2 = new Float32Array(this.h2Dim);
      for (let i = 0; i < this.h2Dim; i++) {
        let sum = b2[i];
        const row = W2[i];
        for (let j = 0; j < this.h1Dim; j++) {
          sum += row[j] * a1[j];
        }
        z2[i] = sum;
        a2[i] = relu(sum);
      }

      const z3 = new Float32Array(this.outDim);
      for (let i = 0; i < this.outDim; i++) {
        let sum = b3[i];
        const row = W3[i];
        for (let j = 0; j < this.h2Dim; j++) {
          sum += row[j] * a2[j];
        }
        z3[i] = sum;
      }

      const probs = softmax(z3);
      let topIdx = 0;
      let runnerIdx = 1;
      for (let i = 0; i < this.outDim; i++) {
        if (probs[i] > probs[topIdx]) {
          runnerIdx = topIdx;
          topIdx = i;
        } else if (i !== topIdx && probs[i] > probs[runnerIdx]) {
          runnerIdx = i;
        }
      }

      return {
        input: input784,
        z1,
        a1,
        z2,
        a2,
        z3,
        probs,
        prediction: topIdx,
        confidence: probs[topIdx],
        runnerUp: runnerIdx,
        runnerConfidence: probs[runnerIdx]
      };
    }

    /**
     * Computes an effective 28x28 input sensitivity map for a target neuron:
     * - Layer 1: direct W1[idx]
     * - Layer 2: weighted combination sum_j W2[idx][j] * W1[j]
     * - Layer 3: weighted combination across W3 -> W2 -> W1
     */
    getReceptiveField(layer, idx) {
      const { W1, W2, W3 } = this.model;
      const rf = new Float32Array(this.inDim);
      if (layer === 1) {
        for (let p = 0; p < this.inDim; p++) rf[p] = W1[idx][p];
        return rf;
      }
      if (layer === 2) {
        for (let j = 0; j < this.h1Dim; j++) {
          const w2 = W2[idx][j];
          const w1Row = W1[j];
          for (let p = 0; p < this.inDim; p++) {
            rf[p] += w2 * w1Row[p];
          }
        }
        return rf;
      }
      if (layer === 3) {
        const h1Weights = new Float32Array(this.h1Dim);
        for (let k = 0; k < this.h2Dim; k++) {
          const w3 = W3[idx][k];
          for (let j = 0; j < this.h1Dim; j++) {
            h1Weights[j] += w3 * W2[k][j];
          }
        }
        for (let j = 0; j < this.h1Dim; j++) {
          const w = h1Weights[j];
          const w1Row = W1[j];
          for (let p = 0; p < this.inDim; p++) {
            rf[p] += w * w1Row[p];
          }
        }
      }
      return rf;
    }
  }

  global.MLPModule = {
    CompactMLP,
    preprocessCanvas
  };
})(window);
