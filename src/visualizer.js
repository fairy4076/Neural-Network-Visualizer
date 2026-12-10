/**
 * Interactive 2D Canvas Network Visualizer for the 784 -> 32 -> 16 -> 10 MLP.
 * Draws a live 28x28 input heat-grid + pooled 7x7 proxy nodes -> H1(32) -> H2(16) -> Out(10),
 * supports neuron hover/click inspection, edge filtering, and animated signal pulses.
 */
(function (global) {
  "use strict";

  class NetworkVisualizer {
    constructor(canvas, mlp, onSelectNeuron) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.mlp = mlp;
      this.onSelectNeuron = onSelectNeuron;

      this.state = null;
      this.edgeCutoff = 0.15;
      this.hovered = null;   // { layer, index }
      this.selected = null;  // { layer, index }

      this.pulseActive = false;
      this.pulseStart = 0;
      this.pulseDuration = 1200; // ms

      this.nodes = {
        0: [], // 7x7 pooled input nodes (49)
        1: [], // H1 (32)
        2: [], // H2 (16)
        3: []  // Output (10)
      };

      this._bindEvents();
      this.resize();
    }

    _bindEvents() {
      this.canvas.addEventListener("mousemove", (e) => {
        const hit = this._hitTest(e);
        const changed =
          (hit === null) !== (this.hovered === null) ||
          (hit && this.hovered && (hit.layer !== this.hovered.layer || hit.index !== this.hovered.index));
        this.hovered = hit;
        this.canvas.style.cursor = hit ? "pointer" : "default";
        if (changed) {
          this.draw();
          if (this.onSelectNeuron) {
            this.onSelectNeuron(this.hovered || this.selected);
          }
        }
      });

      this.canvas.addEventListener("mouseleave", () => {
        if (this.hovered !== null) {
          this.hovered = null;
          this.draw();
          if (this.onSelectNeuron) {
            this.onSelectNeuron(this.selected);
          }
        }
      });

      this.canvas.addEventListener("click", (e) => {
        const hit = this._hitTest(e);
        if (hit) {
          if (this.selected && this.selected.layer === hit.layer && this.selected.index === hit.index) {
            this.selected = null;
          } else {
            this.selected = hit;
          }
        } else {
          this.selected = null;
        }
        this.draw();
        if (this.onSelectNeuron) {
          this.onSelectNeuron(this.selected);
        }
      });

      window.addEventListener("resize", () => this.resize());
    }

    resize() {
      const rect = this.canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(320, rect.width || 680);
      const h = Math.max(320, rect.height || 440);
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
      this.width = w;
      this.height = h;
      this.dpr = dpr;
      this._layoutNodes();
      this.draw();
    }

    _layoutNodes() {
      const w = this.width;
      const h = this.height;
      const padY = 34;

      // Layer 0: 7x7 input grid centered on left
      this.inputGridRect = {
        x: Math.round(w * 0.05),
        y: Math.round(h * 0.5 - 70),
        size: 140
      };
      this.nodes[0] = [];
      const cell = this.inputGridRect.size / 7;
      for (let r = 0; r < 7; r++) {
        for (let c = 0; c < 7; c++) {
          this.nodes[0].push({
            x: this.inputGridRect.x + (c + 0.5) * cell,
            y: this.inputGridRect.y + (r + 0.5) * cell,
            r: 4
          });
        }
      }

      // Layer 1 (32), Layer 2 (16), Layer 3 (10)
      const x1 = w * 0.41;
      const x2 = w * 0.67;
      const x3 = w * 0.89;

      this.nodes[1] = this._columnLayout(32, x1, padY, h - padY, 5.2);
      this.nodes[2] = this._columnLayout(16, x2, padY + 24, h - padY - 24, 8.2);
      this.nodes[3] = this._columnLayout(10, x3, padY + 34, h - padY - 34, 12.5);
    }

    _columnLayout(count, x, top, bottom, radius) {
      const list = [];
      const span = bottom - top;
      for (let i = 0; i < count; i++) {
        const t = count === 1 ? 0.5 : i / (count - 1);
        list.push({ x, y: top + t * span, r: radius });
      }
      return list;
    }

    _hitTest(event) {
      const rect = this.canvas.getBoundingClientRect();
      const mx = event.clientX - rect.left;
      const my = event.clientY - rect.top;

      for (let layer = 1; layer <= 3; layer++) {
        const list = this.nodes[layer];
        for (let i = 0; i < list.length; i++) {
          const n = list[i];
          const dx = mx - n.x;
          const dy = my - n.y;
          const hitR = n.r + 5;
          if (dx * dx + dy * dy <= hitR * hitR) {
            return { layer, index: i };
          }
        }
      }
      return null;
    }

    setState(forwardResult) {
      this.state = forwardResult;
      this.draw();
    }

    setEdgeCutoff(val) {
      this.edgeCutoff = val;
      this.draw();
    }

    setSelected(sel) {
      this.selected = sel;
      this.draw();
    }

    triggerPulse() {
      this.pulseActive = true;
      this.pulseStart = performance.now();
      const step = (now) => {
        const elapsed = now - this.pulseStart;
        if (elapsed >= this.pulseDuration) {
          this.pulseActive = false;
          this.draw();
          return;
        }
        this.draw(elapsed / this.pulseDuration);
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }

    _pooledInput49() {
      const out = new Float32Array(49);
      if (!this.state) return out;
      const inp = this.state.input;
      for (let br = 0; br < 7; br++) {
        for (let bc = 0; bc < 7; bc++) {
          let sum = 0;
          for (let dr = 0; dr < 4; dr++) {
            for (let dc = 0; dc < 4; dc++) {
              sum += inp[(br * 4 + dr) * 28 + (bc * 4 + dc)];
            }
          }
          out[br * 7 + bc] = sum / 16;
        }
      }
      return out;
    }

    _pooledWeightsToH1(h1Idx) {
      const out = new Float32Array(49);
      const row = this.mlp.model.W1[h1Idx];
      for (let br = 0; br < 7; br++) {
        for (let bc = 0; bc < 7; bc++) {
          let sum = 0;
          for (let dr = 0; dr < 4; dr++) {
            for (let dc = 0; dc < 4; dc++) {
              sum += row[(br * 4 + dr) * 28 + (bc * 4 + dc)];
            }
          }
          out[br * 7 + bc] = sum / 16;
        }
      }
      return out;
    }

    draw(pulseT) {
      const ctx = this.ctx;
      ctx.save();
      ctx.scale(this.dpr, this.dpr);

      // Background
      ctx.fillStyle = "#070b18";
      ctx.fillRect(0, 0, this.width, this.height);

      // Layer titles
      ctx.fillStyle = "#8ea0cc";
      ctx.font = "600 11px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Input (28×28)", this.inputGridRect.x + this.inputGridRect.size / 2, 18);
      ctx.fillText("Hidden 1 (32)", this.nodes[1][0].x, 18);
      ctx.fillText("Hidden 2 (16)", this.nodes[2][0].x, 18);
      ctx.fillText("Output (10)", this.nodes[3][0].x, 18);

      const focus = this.hovered || this.selected;
      const in49 = this._pooledInput49();
      const a1 = this.state ? this.state.a1 : new Float32Array(32);
      const a2 = this.state ? this.state.a2 : new Float32Array(16);
      const probs = this.state ? this.state.probs : new Float32Array(10);

      const maxA1 = Math.max(1e-4, ...a1);
      const maxA2 = Math.max(1e-4, ...a2);

      // Draw edges: Input49 -> H1, H1 -> H2, H2 -> Out
      this._drawInputToH1Edges(ctx, in49, a1, maxA1, focus, pulseT);
      this._drawDenseEdges(ctx, 1, 2, a1, maxA1, this.mlp.model.W2, focus, pulseT, 0.33, 0.66);
      this._drawDenseEdges(ctx, 2, 3, a2, maxA2, this.mlp.model.W3, focus, pulseT, 0.66, 1.0);

      // Draw 28x28 input grid on left
      this._drawInputGrid(ctx);

      // Draw Hidden 1, Hidden 2, Output nodes
      this._drawLayerNodes(ctx, 1, a1, maxA1, focus, false);
      this._drawLayerNodes(ctx, 2, a2, maxA2, focus, false);
      this._drawLayerNodes(ctx, 3, probs, 1.0, focus, true);

      ctx.restore();
    }

    _drawInputGrid(ctx) {
      const { x, y, size } = this.inputGridRect;
      ctx.fillStyle = "#000000";
      ctx.fillRect(x - 2, y - 2, size + 4, size + 4);
      ctx.strokeStyle = "#253358";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x - 2, y - 2, size + 4, size + 4);

      if (!this.state) return;
      const pxSize = size / 28;
      const inp = this.state.input;
      for (let r = 0; r < 28; r++) {
        for (let c = 0; c < 28; c++) {
          const v = inp[r * 28 + c];
          if (v <= 0.02) continue;
          const lum = Math.round(v * 255);
          ctx.fillStyle = `rgb(${Math.round(lum * 0.6)}, ${Math.round(lum * 0.92)}, ${lum})`;
          ctx.fillRect(x + c * pxSize, y + r * pxSize, pxSize + 0.4, pxSize + 0.4);
        }
      }
    }

    _drawInputToH1Edges(ctx, in49, a1, maxA1, focus, pulseT) {
      const n0 = this.nodes[0];
      const n1 = this.nodes[1];

      for (let h = 0; h < n1.length; h++) {
        const isFocused = focus && focus.layer === 1 && focus.index === h;
        if (focus && !isFocused) continue;
        if (!focus && a1[h] / maxA1 < 0.15) continue;

        const w49 = this._pooledWeightsToH1(h);
        let maxAbs = 1e-4;
        for (let i = 0; i < 49; i++) {
          const score = Math.abs(w49[i] * in49[i]);
          if (score > maxAbs) maxAbs = score;
        }

        for (let i = 0; i < 49; i++) {
          const sig = in49[i] * w49[i];
          const norm = Math.abs(sig) / maxAbs;
          if (norm < Math.max(0.25, this.edgeCutoff)) continue;

          ctx.beginPath();
          ctx.moveTo(n0[i].x, n0[i].y);
          ctx.lineTo(n1[h].x, n1[h].y);
          ctx.strokeStyle = sig >= 0
            ? `rgba(52, 211, 153, ${Math.min(0.85, norm * 0.65)})`
            : `rgba(251, 113, 133, ${Math.min(0.85, norm * 0.65)})`;
          ctx.lineWidth = isFocused ? 0.8 + norm * 1.4 : 0.6 + norm * 0.9;
          ctx.stroke();

          if (pulseT !== undefined && pulseT <= 0.35) {
            const localT = pulseT / 0.35;
            const px = n0[i].x + (n1[h].x - n0[i].x) * localT;
            const py = n0[i].y + (n1[h].y - n0[i].y) * localT;
            ctx.fillStyle = sig >= 0 ? "#34d399" : "#fb7185";
            ctx.beginPath();
            ctx.arc(px, py, 2.1, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    }

    _drawDenseEdges(ctx, srcLayer, dstLayer, srcAct, maxSrcAct, W, focus, pulseT, tStart, tEnd) {
      const srcNodes = this.nodes[srcLayer];
      const dstNodes = this.nodes[dstLayer];

      // Compute max contribution magnitude for normalization
      let maxMag = 1e-4;
      for (let d = 0; d < dstNodes.length; d++) {
        for (let s = 0; s < srcNodes.length; s++) {
          const mag = Math.abs((srcAct[s] / maxSrcAct) * W[d][s]);
          if (mag > maxMag) maxMag = mag;
        }
      }

      for (let d = 0; d < dstNodes.length; d++) {
        for (let s = 0; s < srcNodes.length; s++) {
          const relatedToFocus =
            !focus ||
            (focus.layer === srcLayer && focus.index === s) ||
            (focus.layer === dstLayer && focus.index === d);

          if (!relatedToFocus) continue;

          const actNorm = srcAct[s] / maxSrcAct;
          const weight = W[d][s];
          const sig = actNorm * weight;
          const magNorm = focus ? Math.min(1, Math.abs(weight) * 1.6) : Math.abs(sig) / maxMag;

          if (!focus && magNorm < this.edgeCutoff) continue;
          if (focus && Math.abs(weight) < 0.08 && actNorm < 0.05) continue;

          const alpha = focus
            ? Math.max(0.18, Math.min(0.92, 0.25 + magNorm * 0.7))
            : Math.min(0.85, 0.12 + magNorm * 0.75);

          ctx.beginPath();
          ctx.moveTo(srcNodes[s].x, srcNodes[s].y);
          ctx.lineTo(dstNodes[d].x, dstNodes[d].y);
          ctx.strokeStyle = (focus && actNorm < 0.01 ? weight : sig) >= 0
            ? `rgba(52, 211, 153, ${alpha})`
            : `rgba(251, 113, 133, ${alpha})`;
          ctx.lineWidth = focus ? 0.7 + magNorm * 2.1 : 0.6 + magNorm * 1.8;
          ctx.stroke();

          if (pulseT !== undefined && pulseT >= tStart && pulseT <= tEnd && actNorm > 0.08 && magNorm > this.edgeCutoff) {
            const localT = (pulseT - tStart) / (tEnd - tStart);
            const px = srcNodes[s].x + (dstNodes[d].x - srcNodes[s].x) * localT;
            const py = srcNodes[s].y + (dstNodes[d].y - srcNodes[s].y) * localT;
            ctx.fillStyle = sig >= 0 ? "#6ee7b7" : "#fda4af";
            ctx.beginPath();
            ctx.arc(px, py, 2.3, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    }

    _drawLayerNodes(ctx, layer, acts, maxAct, focus, isOutput) {
      const list = this.nodes[layer];
      const topPred = this.state ? this.state.prediction : -1;

      for (let i = 0; i < list.length; i++) {
        const n = list[i];
        const intensity = Math.max(0, Math.min(1, acts[i] / maxAct));
        const isFocused = focus && focus.layer === layer && focus.index === i;
        const isTop = isOutput && i === topPred && this.state.confidence > 0.12;

        // Glow for top prediction or selected neuron
        if (isFocused || isTop) {
          ctx.beginPath();
          ctx.arc(n.x, n.y, n.r + 5, 0, Math.PI * 2);
          ctx.fillStyle = isFocused ? "rgba(251, 191, 36, 0.25)" : "rgba(52, 211, 153, 0.22)";
          ctx.fill();
        }

        // Fill by activation intensity
        const rCol = Math.round(20 + intensity * 36);
        const gCol = Math.round(30 + intensity * 185);
        const bCol = Math.round(58 + intensity * 190);
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgb(${rCol}, ${gCol}, ${bCol})`;
        ctx.fill();

        ctx.lineWidth = isFocused ? 2.2 : (isTop ? 2 : 1.2);
        ctx.strokeStyle = isFocused ? "#fbbf24" : (isTop ? "#34d399" : "#334155");
        ctx.stroke();

        if (isOutput) {
          ctx.fillStyle = isTop ? "#34d399" : "#e6ecff";
          ctx.font = isTop ? "700 12px -apple-system, sans-serif" : "600 11px -apple-system, sans-serif";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(`${i}`, n.x + n.r + 7, n.y);
          ctx.fillStyle = "#8ea0cc";
          ctx.font = "500 10px -apple-system, sans-serif";
          ctx.fillText(`${Math.round(acts[i] * 100)}%`, n.x + n.r + 20, n.y);
        }
      }
    }
  }

  global.NetworkVisualizer = NetworkVisualizer;
})(window);
