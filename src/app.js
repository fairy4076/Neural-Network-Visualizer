/**
 * Main application controller: wires the drawing canvas, MNIST sample loader,
 * MLP forward inference, interactive network visualizer, and telemetry panels.
 */
(function () {
  "use strict";

  const modelData = window.MNIST_MODEL;
  const samples = window.MNIST_SAMPLES || [];
  const mlp = new window.MLPModule.CompactMLP(modelData);

  // DOM refs
  const drawCanvas = document.getElementById("draw-canvas");
  const drawCtx = drawCanvas.getContext("2d", { willReadFrequently: true });
  const previewCanvas = document.getElementById("preview-canvas");
  const previewCtx = previewCanvas.getContext("2d");
  const rfCanvas = document.getElementById("rf-canvas");
  const rfCtx = rfCanvas.getContext("2d");

  const btnDraw = document.getElementById("btn-draw");
  const btnErase = document.getElementById("btn-erase");
  const btnClear = document.getElementById("btn-clear");
  const btnPulse = document.getElementById("btn-pulse");
  const btnRandom = document.getElementById("btn-random-sample");
  const btnResetSelect = document.getElementById("btn-reset-select");
  const brushSlider = document.getElementById("brush-size");
  const brushVal = document.getElementById("brush-size-val");
  const toggleCenter = document.getElementById("toggle-center");
  const edgeSlider = document.getElementById("edge-threshold");
  const edgeVal = document.getElementById("edge-threshold-val");
  const digitButtonsWrap = document.getElementById("digit-buttons");
  const probBarsWrap = document.getElementById("prob-bars");
  const h1Strip = document.getElementById("h1-strip");
  const h2Strip = document.getElementById("h2-strip");

  // Badges
  document.getElementById("badge-acc").textContent = `MNIST Test Acc: ${modelData.testAccuracy.toFixed(2)}%`;
  document.getElementById("badge-params").textContent = `${modelData.parameters.toLocaleString()} Params`;

  // State
  let eraseMode = false;
  let isDrawing = false;
  let lastPt = null;
  let brushRadius = Number(brushSlider.value);
  let lastForward = null;
  let lastSamplesByDigit = {};
  let customInput784 = null; // non-null when loaded directly from an MNIST sample

  // Build probability bars (0..9)
  const probRows = [];
  for (let d = 0; d < 10; d++) {
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <span class="prob-digit">${d}</span>
      <div class="prob-track"><div class="prob-fill"></div></div>
      <span class="prob-pct">0.0%</span>
    `;
    row.addEventListener("click", () => {
      const sel = { layer: 3, index: d };
      visualizer.setSelected(sel);
      updateInspector(sel);
    });
    probBarsWrap.appendChild(row);
    probRows.push({
      row,
      fill: row.querySelector(".prob-fill"),
      pct: row.querySelector(".prob-pct")
    });
  }

  // Build Hidden Layer activation strip bars
  function buildStrip(container, count, layerIdx) {
    const bars = [];
    for (let i = 0; i < count; i++) {
      const bar = document.createElement("div");
      bar.className = "act-bar";
      bar.style.height = "2px";
      bar.title = `H${layerIdx} #${i}`;
      bar.addEventListener("click", () => {
        const sel = { layer: layerIdx, index: i };
        visualizer.setSelected(sel);
        updateInspector(sel);
      });
      container.appendChild(bar);
      bars.push(bar);
    }
    return bars;
  }

  const h1Bars = buildStrip(h1Strip, 32, 1);
  const h2Bars = buildStrip(h2Strip, 16, 2);

  // Build digit sample buttons
  for (let d = 0; d < 10; d++) {
    lastSamplesByDigit[d] = 0;
    const btn = document.createElement("button");
    btn.className = "digit-btn";
    btn.textContent = String(d);
    btn.title = `Load a real MNIST test '${d}'`;
    btn.addEventListener("click", () => loadDigitSample(d));
    digitButtonsWrap.appendChild(btn);
  }

  // Visualizer instance
  const visualizer = new window.NetworkVisualizer(
    document.getElementById("network-canvas"),
    mlp,
    updateInspector
  );

  function clearCanvas() {
    drawCtx.fillStyle = "#000000";
    drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
    customInput784 = null;
    runInference();
  }

  function render28x28Preview(arr784) {
    const img = previewCtx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = Math.max(0, Math.min(255, Math.round(arr784[i] * 255)));
      img.data[i * 4] = v;
      img.data[i * 4 + 1] = v;
      img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    const off = document.createElement("canvas");
    off.width = 28;
    off.height = 28;
    off.getContext("2d").putImageData(img, 0, 0);
    previewCtx.imageSmoothingEnabled = false;
    previewCtx.clearRect(0, 0, previewCanvas.width, previewCanvas.height);
    previewCtx.drawImage(off, 0, 0, previewCanvas.width, previewCanvas.height);
  }

  function drawSampleOnPad(pixels784) {
    const off = document.createElement("canvas");
    off.width = 28;
    off.height = 28;
    const octx = off.getContext("2d");
    const img = octx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = pixels784[i];
      img.data[i * 4] = v;
      img.data[i * 4 + 1] = v;
      img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    drawCtx.fillStyle = "#000000";
    drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
    drawCtx.imageSmoothingEnabled = true;
    drawCtx.drawImage(off, 0, 0, drawCanvas.width, drawCanvas.height);
  }

  function loadDigitSample(digit) {
    const matching = samples.filter((s) => s.label === digit);
    if (!matching.length) return;
    const idx = lastSamplesByDigit[digit] % matching.length;
    lastSamplesByDigit[digit]++;
    const sample = matching[idx];

    drawSampleOnPad(sample.pixels);
    const arr = new Float32Array(784);
    for (let i = 0; i < 784; i++) arr[i] = sample.pixels[i] / 255;
    customInput784 = arr;
    runInference();
    visualizer.triggerPulse();
  }

  function loadRandomSample() {
    if (!samples.length) return;
    const sample = samples[Math.floor(Math.random() * samples.length)];
    drawSampleOnPad(sample.pixels);
    const arr = new Float32Array(784);
    for (let i = 0; i < 784; i++) arr[i] = sample.pixels[i] / 255;
    customInput784 = arr;
    runInference();
    visualizer.triggerPulse();
  }

  function runInference() {
    let input784;
    if (customInput784) {
      input784 = customInput784;
    } else {
      const imgData = drawCtx.getImageData(0, 0, drawCanvas.width, drawCanvas.height);
      input784 = window.MLPModule.preprocessCanvas(
        imgData,
        drawCanvas.width,
        drawCanvas.height,
        toggleCenter.checked
      );
    }

    render28x28Preview(input784);
    const res = mlp.forward(input784);
    lastForward = res;

    // Check if canvas is blank
    let inkSum = 0;
    for (let i = 0; i < 784; i++) inkSum += input784[i];
    const isBlank = inkSum < 1.5;

    const predDigitEl = document.getElementById("pred-digit");
    const predConfEl = document.getElementById("pred-conf");
    const predRunnerEl = document.getElementById("pred-runner");

    if (isBlank) {
      predDigitEl.textContent = "-";
      predConfEl.textContent = "Draw or pick a sample";
      predRunnerEl.textContent = "";
    } else {
      predDigitEl.textContent = String(res.prediction);
      predConfEl.textContent = `${(res.confidence * 100).toFixed(1)}% confidence`;
      predRunnerEl.textContent = `Runner-up: ${res.runnerUp} (${(res.runnerConfidence * 100).toFixed(1)}%)`;
    }

    for (let d = 0; d < 10; d++) {
      const pct = isBlank ? 0 : res.probs[d] * 100;
      probRows[d].fill.style.width = `${pct.toFixed(1)}%`;
      probRows[d].pct.textContent = `${pct.toFixed(1)}%`;
      probRows[d].row.classList.toggle("top", !isBlank && d === res.prediction);
    }

    const max1 = Math.max(1e-4, ...res.a1);
    for (let i = 0; i < 32; i++) {
      const h = isBlank ? 2 : Math.max(2, Math.round((res.a1[i] / max1) * 32));
      h1Bars[i].style.height = `${h}px`;
    }
    const max2 = Math.max(1e-4, ...res.a2);
    for (let i = 0; i < 16; i++) {
      const h = isBlank ? 2 : Math.max(2, Math.round((res.a2[i] / max2) * 32));
      h2Bars[i].style.height = `${h}px`;
    }

    visualizer.setState(res);
    updateInspector(visualizer.hovered || visualizer.selected);
  }

  function renderReceptiveField(rf784) {
    let maxAbs = 1e-4;
    for (let i = 0; i < 784; i++) {
      const a = Math.abs(rf784[i]);
      if (a > maxAbs) maxAbs = a;
    }

    const off = document.createElement("canvas");
    off.width = 28;
    off.height = 28;
    const octx = off.getContext("2d");
    const img = octx.createImageData(28, 28);

    for (let i = 0; i < 784; i++) {
      const norm = rf784[i] / maxAbs;
      let r = 8, g = 14, b = 30;
      if (norm >= 0) {
        r = Math.round(10 + norm * 42);
        g = Math.round(18 + norm * 210);
        b = Math.round(35 + norm * 130);
      } else {
        const n = -norm;
        r = Math.round(18 + n * 235);
        g = Math.round(14 + n * 85);
        b = Math.round(35 + n * 105);
      }
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    rfCtx.imageSmoothingEnabled = false;
    rfCtx.clearRect(0, 0, rfCanvas.width, rfCanvas.height);
    rfCtx.drawImage(off, 0, 0, rfCanvas.width, rfCanvas.height);
  }

  function updateInspector(sel) {
    const titleEl = document.getElementById("inspector-title");
    const layerEl = document.getElementById("inspector-layer");
    const descEl = document.getElementById("inspector-desc");
    const statZ = document.getElementById("stat-z");
    const statA = document.getElementById("stat-a");
    const statB = document.getElementById("stat-b");
    const statTop = document.getElementById("stat-top");
    const rfCap = document.getElementById("rf-caption");

    h1Bars.forEach((b, idx) => b.classList.toggle("selected", Boolean(sel && sel.layer === 1 && sel.index === idx)));
    h2Bars.forEach((b, idx) => b.classList.toggle("selected", Boolean(sel && sel.layer === 2 && sel.index === idx)));

    if (!sel) {
      titleEl.textContent = "Neuron Inspector";
      layerEl.textContent = "Click or hover a neuron";
      descEl.textContent =
        "Hover or click any neuron in Hidden Layer 1 (32), Hidden Layer 2 (16), or Output (10) to inspect its learned 28×28 receptive field, bias, activation, and top incoming connections.";
      statZ.textContent = "--";
      statA.textContent = "--";
      statB.textContent = "--";
      statTop.textContent = "--";
      rfCap.textContent = "28×28 Weight Map";
      rfCtx.fillStyle = "#050814";
      rfCtx.fillRect(0, 0, rfCanvas.width, rfCanvas.height);
      return;
    }

    const { layer, index } = sel;
    const rf = mlp.getReceptiveField(layer, index);
    renderReceptiveField(rf);

    if (layer === 1) {
      titleEl.textContent = `Hidden 1 — Neuron #${index}`;
      layerEl.textContent = "ReLU (Layer 1 of 32)";
      rfCap.textContent = `W1[${index}] Template`;
      statZ.textContent = lastForward ? lastForward.z1[index].toFixed(3) : "--";
      statA.textContent = lastForward ? lastForward.a1[index].toFixed(3) : "--";
      statB.textContent = modelData.b1[index].toFixed(3);
      statTop.textContent = "784 pixels";
      descEl.textContent = "Direct 28×28 weight template learned from MNIST pixels. Green regions excite this feature; coral regions inhibit it.";
    } else if (layer === 2) {
      titleEl.textContent = `Hidden 2 — Neuron #${index}`;
      layerEl.textContent = "ReLU (Layer 2 of 16)";
      rfCap.textContent = `Composite RF (H2 #${index})`;
      statZ.textContent = lastForward ? lastForward.z2[index].toFixed(3) : "--";
      statA.textContent = lastForward ? lastForward.a2[index].toFixed(3) : "--";
      statB.textContent = modelData.b2[index].toFixed(3);

      const topSrc = modelData.W2[index]
        .map((w, i) => ({ i, w }))
        .sort((a, b) => Math.abs(b.w) - Math.abs(a.w))
        .slice(0, 3)
        .map((o) => `H1#${o.i}(${o.w >= 0 ? "+" : ""}${o.w.toFixed(1)})`)
        .join(" ");
      statTop.textContent = topSrc;
      descEl.textContent = "Combines Hidden 1 stroke detectors into higher-level digit motifs (loops, corners, stems).";
    } else if (layer === 3) {
      titleEl.textContent = `Output — Digit '${index}'`;
      layerEl.textContent = "Softmax Class";
      rfCap.textContent = `Class '${index}' Sensitivity`;
      statZ.textContent = lastForward ? lastForward.z3[index].toFixed(3) : "--";
      statA.textContent = lastForward ? `${(lastForward.probs[index] * 100).toFixed(1)}%` : "--";
      statB.textContent = modelData.b3[index].toFixed(3);

      const topSrc = modelData.W3[index]
        .map((w, i) => ({ i, w }))
        .sort((a, b) => Math.abs(b.w) - Math.abs(a.w))
        .slice(0, 3)
        .map((o) => `H2#${o.i}(${o.w >= 0 ? "+" : ""}${o.w.toFixed(1)})`)
        .join(" ");
      statTop.textContent = topSrc;
      descEl.textContent = `Accumulates evidence from Hidden 2 features to score digit '${index}' before Softmax normalization.`;
    }
  }

  // Drawing pointer events
  function getCanvasPos(e) {
    const rect = drawCanvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * drawCanvas.width,
      y: ((e.clientY - rect.top) / rect.height) * drawCanvas.height
    };
  }

  function strokeSegment(from, to) {
    drawCtx.lineCap = "round";
    drawCtx.lineJoin = "round";
    drawCtx.lineWidth = brushRadius * 2;
    drawCtx.strokeStyle = eraseMode ? "#000000" : "#ffffff";
    drawCtx.beginPath();
    drawCtx.moveTo(from.x, from.y);
    drawCtx.lineTo(to.x, to.y);
    drawCtx.stroke();
  }

  drawCanvas.addEventListener("pointerdown", (e) => {
    drawCanvas.setPointerCapture(e.pointerId);
    customInput784 = null;
    isDrawing = true;
    lastPt = getCanvasPos(e);
    strokeSegment(lastPt, lastPt);
    runInference();
  });

  drawCanvas.addEventListener("pointermove", (e) => {
    if (!isDrawing) return;
    const pt = getCanvasPos(e);
    strokeSegment(lastPt, pt);
    lastPt = pt;
    runInference();
  });

  function stopDrawing() {
    isDrawing = false;
    lastPt = null;
  }

  drawCanvas.addEventListener("pointerup", stopDrawing);
  drawCanvas.addEventListener("pointercancel", stopDrawing);

  // Controls
  btnDraw.addEventListener("click", () => {
    eraseMode = false;
    btnDraw.classList.add("btn-active");
    btnErase.classList.remove("btn-active");
  });

  btnErase.addEventListener("click", () => {
    eraseMode = true;
    btnErase.classList.add("btn-active");
    btnDraw.classList.remove("btn-active");
  });

  btnClear.addEventListener("click", clearCanvas);
  btnPulse.addEventListener("click", () => visualizer.triggerPulse());
  btnRandom.addEventListener("click", loadRandomSample);
  btnResetSelect.addEventListener("click", () => {
    visualizer.setSelected(null);
    updateInspector(null);
  });

  brushSlider.addEventListener("input", () => {
    brushRadius = Number(brushSlider.value);
    brushVal.textContent = `${brushRadius} px`;
  });

  toggleCenter.addEventListener("change", () => {
    customInput784 = null;
    runInference();
  });

  edgeSlider.addEventListener("input", () => {
    const pct = Number(edgeSlider.value);
    edgeVal.textContent = `${pct}%`;
    visualizer.setEdgeCutoff(pct / 100);
  });

  // Initialize with a real MNIST digit '5' or '3' so the UI comes alive immediately
  clearCanvas();
  loadDigitSample(3);
})();
