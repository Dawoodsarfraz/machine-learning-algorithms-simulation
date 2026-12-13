/* ================= 8. SMALL NEURAL NETWORK SIMULATOR ================= */
const nnCanvas = document.getElementById('nn-canvas');
const nnCtx = nnCanvas.getContext('2d');
let nnPoints = [];
let nnWeightsIn = [];
let nnBiasIn = [];
let nnWeightsOut = [];
let nnBiasOut = 0;
let nnEpoch = 0;
let nnTimer = null;

function initNetworkData() {
  stopNetwork();
  nnPoints = Array.from({ length: 180 }, () => {
    const x = 0.06 + Math.random() * 0.88;
    const y = 0.06 + Math.random() * 0.88;
    return { x, y, label: Number((x > 0.5) !== (y > 0.5)) };
  });
  resetNetwork();
}

function resetNetwork() {
  stopNetwork();
  nnWeightsIn = Array.from({ length: 4 }, () => [randNormal(0, 1), randNormal(0, 1)]);
  nnBiasIn = Array.from({ length: 4 }, () => randNormal(0, 0.2));
  nnWeightsOut = Array.from({ length: 4 }, () => randNormal(0, 1));
  nnBiasOut = randNormal(0, 0.2);
  nnEpoch = 0;
  updateNetwork();
}

function networkForward(x, y) {
  const inputX = 2 * x - 1;
  const inputY = 2 * y - 1;
  const hidden = nnWeightsIn.map((weights, i) => sigmoid(weights[0] * inputX + weights[1] * inputY + nnBiasIn[i]));
  const output = sigmoid(hidden.reduce((sum, value, i) => sum + value * nnWeightsOut[i], nnBiasOut));
  return { hidden, output };
}

function stepNetwork(render = true) {
  if (!nnPoints.length) return;
  const gradIn = Array.from({ length: 4 }, () => [0, 0]);
  const gradBiasIn = Array.from({ length: 4 }, () => 0);
  const gradOut = Array.from({ length: 4 }, () => 0);
  let gradBiasOut = 0;
  for (const p of nnPoints) {
    const { hidden, output } = networkForward(p.x, p.y);
    const inputX = 2 * p.x - 1;
    const inputY = 2 * p.y - 1;
    const deltaOut = output - p.label;
    gradBiasOut += deltaOut;
    for (let i = 0; i < hidden.length; i++) {
      gradOut[i] += deltaOut * hidden[i];
      const deltaHidden = deltaOut * nnWeightsOut[i] * hidden[i] * (1 - hidden[i]);
      gradBiasIn[i] += deltaHidden;
      gradIn[i][0] += deltaHidden * inputX;
      gradIn[i][1] += deltaHidden * inputY;
    }
  }
  const rate = Number(document.getElementById('nn-rate').value) / nnPoints.length;
  nnBiasOut -= rate * gradBiasOut;
  nnWeightsOut = nnWeightsOut.map((weight, i) => weight - rate * gradOut[i]);
  nnBiasIn = nnBiasIn.map((bias, i) => bias - rate * gradBiasIn[i]);
  nnWeightsIn = nnWeightsIn.map((weights, i) => [
    weights[0] - rate * gradIn[i][0],
    weights[1] - rate * gradIn[i][1]
  ]);
  nnEpoch++;
  updateNetwork(render);
}

function updateNetwork(render = false) {
  if (!nnPoints.length) return;
  const correct = nnPoints.filter(p => Number(networkForward(p.x, p.y).output >= 0.5) === p.label).length;
  document.getElementById('nn-epoch').textContent = nnEpoch;
  document.getElementById('nn-accuracy').textContent = `${Math.round(100 * correct / nnPoints.length)}%`;
  if (render || nnEpoch % 4 === 0) drawNetwork();
}

function toggleNetwork() {
  if (nnTimer) stopNetwork();
  else {
    document.getElementById('nn-run-btn').textContent = 'Pause';
    nnTimer = setInterval(() => stepNetwork(false), 45);
  }
}

function stopNetwork() {
  clearInterval(nnTimer);
  nnTimer = null;
  const button = document.getElementById('nn-run-btn');
  if (button) button.textContent = 'Train';
}

function drawNetwork() {
  const { width: w, height: h } = nnCanvas;
  for (let px = 0; px < w; px += 8) {
    for (let py = 0; py < h; py += 8) {
      const probability = networkForward(px / w, 1 - py / h).output;
      nnCtx.fillStyle = `rgba(${Math.round(56 + probability * 195)}, ${Math.round(189 - probability * 77)}, ${Math.round(248 - probability * 35)}, 0.24)`;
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
}
