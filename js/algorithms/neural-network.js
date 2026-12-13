/* ================= NEURAL NETWORK SIMULATOR (Spiral Dataset) ================= */
/* Optimizers: SGD, Momentum, Nesterov, Adam, AdamW */
/* Initializations: Zero, Random, He, Xavier */
const nnCanvas = document.getElementById('nn-canvas');
const nnCtx = nnCanvas.getContext('2d');
let nnPoints = [];
let nnWeightsIn = [], nnBiasIn = [], nnWeightsOut = [], nnBiasOut = 0;
let nnEpoch = 0, nnTimer = null, nnTrainStart = 0;
// Optimizer velocity/moment state
let nnVwIn = [], nnVbIn = [], nnVwOut = [], nnVbOut = 0;
let nnMwIn = [], nnMbIn = [], nnMwOut = [], nnMbOut = 0;
const NN_HIDDEN = 8;

function initNetworkData() {
  stopNetwork();
  nnPoints = generateSpiralData();
  resetNetwork();
}

function nnInitWeights() {
  const method = document.getElementById('nn-init').value;
  const fanIn = 2, fanHidden = NN_HIDDEN;
  if (method === 'zero') {
    nnWeightsIn = Array.from({ length: NN_HIDDEN }, () => [0, 0]);
    nnBiasIn = Array(NN_HIDDEN).fill(0);
    nnWeightsOut = Array(NN_HIDDEN).fill(0);
    nnBiasOut = 0;
  } else if (method === 'random') {
    nnWeightsIn = Array.from({ length: NN_HIDDEN }, () => [randNormal(0, 1), randNormal(0, 1)]);
    nnBiasIn = Array.from({ length: NN_HIDDEN }, () => randNormal(0, 0.2));
    nnWeightsOut = Array.from({ length: NN_HIDDEN }, () => randNormal(0, 1));
    nnBiasOut = randNormal(0, 0.2);
  } else if (method === 'he') {
    const stdIn = Math.sqrt(2 / fanIn), stdOut = Math.sqrt(2 / fanHidden);
    nnWeightsIn = Array.from({ length: NN_HIDDEN }, () => [randNormal(0, stdIn), randNormal(0, stdIn)]);
    nnBiasIn = Array(NN_HIDDEN).fill(0);
    nnWeightsOut = Array.from({ length: NN_HIDDEN }, () => randNormal(0, stdOut));
    nnBiasOut = 0;
  } else { // xavier
    const stdIn = Math.sqrt(2 / (fanIn + NN_HIDDEN)), stdOut = Math.sqrt(2 / (fanHidden + 1));
    nnWeightsIn = Array.from({ length: NN_HIDDEN }, () => [randNormal(0, stdIn), randNormal(0, stdIn)]);
    nnBiasIn = Array(NN_HIDDEN).fill(0);
    nnWeightsOut = Array.from({ length: NN_HIDDEN }, () => randNormal(0, stdOut));
    nnBiasOut = 0;
  }
}

function nnResetOptState() {
  nnVwIn = Array.from({ length: NN_HIDDEN }, () => [0, 0]);
  nnVbIn = Array(NN_HIDDEN).fill(0);
  nnVwOut = Array(NN_HIDDEN).fill(0);
  nnVbOut = 0;
  nnMwIn = Array.from({ length: NN_HIDDEN }, () => [0, 0]);
  nnMbIn = Array(NN_HIDDEN).fill(0);
  nnMwOut = Array(NN_HIDDEN).fill(0);
  nnMbOut = 0;
}

function resetNetwork() {
  stopNetwork();
  nnInitWeights();
  nnResetOptState();
  nnEpoch = 0;
  nnTrainStart = 0;
  document.getElementById('nn-time').textContent = '0ms';
  updateNetwork(true);
}

function networkForward(x, y) {
  const ix = 2 * x - 1, iy = 2 * y - 1;
  const hidden = nnWeightsIn.map((w, i) => sigmoid(w[0] * ix + w[1] * iy + nnBiasIn[i]));
  const output = sigmoid(hidden.reduce((sum, h, i) => sum + h * nnWeightsOut[i], nnBiasOut));
  return { hidden, output };
}

function stepNetwork(render = true) {
  if (!nnPoints.length) return;
  if (nnTrainStart === 0) nnTrainStart = performance.now();
  const gradIn = Array.from({ length: NN_HIDDEN }, () => [0, 0]);
  const gradBiasIn = Array(NN_HIDDEN).fill(0);
  const gradOut = Array(NN_HIDDEN).fill(0);
  let gradBiasOut = 0;

  for (const p of nnPoints) {
    const { hidden, output } = networkForward(p.x, p.y);
    const ix = 2 * p.x - 1, iy = 2 * p.y - 1;
    const dOut = output - p.label;
    gradBiasOut += dOut;
    for (let i = 0; i < NN_HIDDEN; i++) {
      gradOut[i] += dOut * hidden[i];
      const dH = dOut * nnWeightsOut[i] * hidden[i] * (1 - hidden[i]);
      gradBiasIn[i] += dH;
      gradIn[i][0] += dH * ix;
      gradIn[i][1] += dH * iy;
    }
  }

  const n = nnPoints.length;
  const lr = Number(document.getElementById('nn-rate').value) / n;
  const opt = document.getElementById('nn-optimizer').value;
  nnEpoch++;

  if (opt === 'sgd') {
    nnBiasOut -= lr * gradBiasOut;
    nnWeightsOut = nnWeightsOut.map((w, i) => w - lr * gradOut[i]);
    nnBiasIn = nnBiasIn.map((b, i) => b - lr * gradBiasIn[i]);
    nnWeightsIn = nnWeightsIn.map((w, i) => [w[0] - lr * gradIn[i][0], w[1] - lr * gradIn[i][1]]);
  } else if (opt === 'momentum') {
    const beta = 0.9;
    nnVbOut = beta * nnVbOut + lr * gradBiasOut; nnBiasOut -= nnVbOut;
    nnVwOut = nnVwOut.map((v, i) => { const nv = beta * v + lr * gradOut[i]; nnWeightsOut[i] -= nv; return nv; });
    nnVbIn = nnVbIn.map((v, i) => { const nv = beta * v + lr * gradBiasIn[i]; nnBiasIn[i] -= nv; return nv; });
    nnVwIn = nnVwIn.map((v, i) => {
      const nv = [beta * v[0] + lr * gradIn[i][0], beta * v[1] + lr * gradIn[i][1]];
      nnWeightsIn[i] = [nnWeightsIn[i][0] - nv[0], nnWeightsIn[i][1] - nv[1]];
      return nv;
    });
  } else if (opt === 'nesterov') {
    const beta = 0.9;
    const prevVbOut = nnVbOut; nnVbOut = beta * nnVbOut + lr * gradBiasOut; nnBiasOut -= -beta * prevVbOut + (1 + beta) * nnVbOut;
    nnVwOut = nnVwOut.map((v, i) => {
      const pv = v, nv = beta * v + lr * gradOut[i];
      nnWeightsOut[i] -= -beta * pv + (1 + beta) * nv; return nv;
    });
    nnVbIn = nnVbIn.map((v, i) => {
      const pv = v, nv = beta * v + lr * gradBiasIn[i];
      nnBiasIn[i] -= -beta * pv + (1 + beta) * nv; return nv;
    });
    nnVwIn = nnVwIn.map((v, i) => {
      const pv = v, nv = [beta * v[0] + lr * gradIn[i][0], beta * v[1] + lr * gradIn[i][1]];
      nnWeightsIn[i] = [nnWeightsIn[i][0] - (-beta * pv[0] + (1 + beta) * nv[0]),
                        nnWeightsIn[i][1] - (-beta * pv[1] + (1 + beta) * nv[1])];
      return nv;
    });
  } else if (opt === 'adam' || opt === 'adamw') {
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const wd = opt === 'adamw' ? 0.01 : 0;
    const t = nnEpoch;
    const adamUpdate = (w, g, m, v) => {
      const nm = b1 * m + (1 - b1) * g;
      const nv = b2 * v + (1 - b2) * g * g;
      const mh = nm / (1 - Math.pow(b1, t));
      const vh = nv / (1 - Math.pow(b2, t));
      return { w: w - lr * mh / (Math.sqrt(vh) + eps) - lr * wd * w, m: nm, v: nv };
    };
    // Output bias
    let r = adamUpdate(nnBiasOut, gradBiasOut, nnMbOut, nnVbOut);
    nnBiasOut = r.w; nnMbOut = r.m; nnVbOut = r.v;
    // Output weights
    for (let i = 0; i < NN_HIDDEN; i++) {
      r = adamUpdate(nnWeightsOut[i], gradOut[i], nnMwOut[i], nnVwOut[i]);
      nnWeightsOut[i] = r.w; nnMwOut[i] = r.m; nnVwOut[i] = r.v;
    }
    // Hidden biases
    for (let i = 0; i < NN_HIDDEN; i++) {
      r = adamUpdate(nnBiasIn[i], gradBiasIn[i], nnMbIn[i], nnVbIn[i]);
      nnBiasIn[i] = r.w; nnMbIn[i] = r.m; nnVbIn[i] = r.v;
    }
    // Hidden weights
    for (let i = 0; i < NN_HIDDEN; i++) {
      for (let j = 0; j < 2; j++) {
        r = adamUpdate(nnWeightsIn[i][j], gradIn[i][j], nnMwIn[i][j], nnVwIn[i][j]);
        nnWeightsIn[i][j] = r.w; nnMwIn[i][j] = r.m; nnVwIn[i][j] = r.v;
      }
    }
  }
  updateNetwork(render);
}

function updateNetwork(render = false) {
  if (!nnPoints.length) return;
  const correct = nnPoints.filter(p => Number(networkForward(p.x, p.y).output >= 0.5) === p.label).length;
  document.getElementById('nn-epoch').textContent = nnEpoch;
  document.getElementById('nn-accuracy').textContent = `${Math.round(100 * correct / nnPoints.length)}%`;
  if (nnTrainStart > 0)
    document.getElementById('nn-time').textContent = `${Math.round(performance.now() - nnTrainStart)}ms`;
  if (render || nnEpoch % 4 === 0) drawNetwork();
}

function runNEpochs() {
  const targetEpochs = Number(document.getElementById('nn-epochs').value);
  stopNetwork();
  nnTrainStart = performance.now();
  for (let i = 0; i < targetEpochs; i++) stepNetwork(false);
  updateNetwork(true);
}

function toggleNetwork() {
  if (nnTimer) stopNetwork();
  else {
    if (nnTrainStart === 0) nnTrainStart = performance.now();
    document.getElementById('nn-run-btn').textContent = 'Pause';
    nnTimer = setInterval(() => stepNetwork(false), 30);
  }
}

function stopNetwork() {
  clearInterval(nnTimer); nnTimer = null;
  const btn = document.getElementById('nn-run-btn');
  if (btn) btn.textContent = 'Train';
}

function drawNetwork() {
  const { width: w, height: h } = nnCanvas;
  nnCtx.clearRect(0, 0, w, h);
  for (let px = 0; px < w; px += 8) {
    for (let py = 0; py < h; py += 8) {
      const prob = networkForward(px / w, 1 - py / h).output;
      const label = prob >= 0.5 ? 1 : 0;
      nnCtx.fillStyle = `${CLASS_COLORS[label]}28`;
      nnCtx.fillRect(px, py, 8, 8);
    }
  }
  for (const p of nnPoints) {
    nnCtx.beginPath();
    nnCtx.arc(p.x * w, (1 - p.y) * h, 4.5, 0, Math.PI * 2);
    nnCtx.fillStyle = CLASS_COLORS[p.label];
    nnCtx.fill();
    nnCtx.strokeStyle = '#090d16';
    nnCtx.lineWidth = 1.2;
    nnCtx.stroke();
  }
  // Legend
  nnCtx.fillStyle = CLASS_COLORS[0];
  nnCtx.fillRect(w - 110, 14, 10, 10);
  nnCtx.fillStyle = '#f8fafc';
  nnCtx.font = '600 11px system-ui';
  nnCtx.textAlign = 'left';
  nnCtx.fillText('Class 0', w - 96, 23);
  nnCtx.fillStyle = CLASS_COLORS[1];
  nnCtx.fillRect(w - 110, 30, 10, 10);
  nnCtx.fillStyle = '#f8fafc';
  nnCtx.fillText('Class 1', w - 96, 39);
}
