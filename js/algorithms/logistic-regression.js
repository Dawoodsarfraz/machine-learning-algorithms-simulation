/* ================= LOGISTIC REGRESSION SIMULATOR (Customer Churn) ================= */
const logCanvas = document.getElementById('log-canvas');
const logCtx = logCanvas.getContext('2d');
let logPoints = [];
let logWeights = [0, 0, 0]; // w_charges, w_tenure, bias
let logEpoch = 0;
let logTimer = null;

const CHURN_CHARGES_MIN = 20, CHURN_CHARGES_MAX = 100;
const CHURN_TENURE_MIN = 1, CHURN_TENURE_MAX = 72;

function initLogisticData() {
  stopLogistic();
  const raw = generateChurnData();
  logPoints = raw.map(row => ({
    charges: (row.monthlyCharges - CHURN_CHARGES_MIN) / (CHURN_CHARGES_MAX - CHURN_CHARGES_MIN),
    tenure: (row.tenure - CHURN_TENURE_MIN) / (CHURN_TENURE_MAX - CHURN_TENURE_MIN),
    x: (row.monthlyCharges - CHURN_CHARGES_MIN) / (CHURN_CHARGES_MAX - CHURN_CHARGES_MIN),
    y: (row.tenure - CHURN_TENURE_MIN) / (CHURN_TENURE_MAX - CHURN_TENURE_MIN),
    label: row.churned
  }));
  resetLogistic();
}

function predictLogistic(x, y) {
  return sigmoid(logWeights[0] * x + logWeights[1] * y + logWeights[2]);
}

function stepLogistic() {
  if (!logPoints.length) return;
  const gradients = [0, 0, 0];
  for (const p of logPoints) {
    const features = [p.charges, p.tenure, 1];
    const score = features.reduce((sum, val, i) => sum + logWeights[i] * val, 0);
    const error = sigmoid(score) - p.label;
    features.forEach((val, i) => gradients[i] += error * val);
  }
  const rate = Number(document.getElementById('log-rate').value) / logPoints.length;
  logWeights = logWeights.map((w, i) => w - rate * gradients[i]);
  logEpoch++;
  updateLogistic();
}

function updateLogistic() {
  const correct = logPoints.filter(p => {
    const score = logWeights[0] * p.charges + logWeights[1] * p.tenure + logWeights[2];
    return Number(sigmoid(score) >= 0.5) === p.label;
  }).length;
  document.getElementById('log-epoch').textContent = logEpoch;
  document.getElementById('log-accuracy').textContent = `${Math.round(100 * correct / logPoints.length)}%`;
  document.getElementById('log-weights').textContent =
    `Charges ${logWeights[0].toFixed(2)} · Tenure ${logWeights[1].toFixed(2)} · bias ${logWeights[2].toFixed(2)}`;
  drawLogistic();
}

function resetLogistic() {
  stopLogistic();
  logWeights = [0, 0, 0];
  logEpoch = 0;
  updateLogistic();
}

function toggleLogistic() {
  if (logTimer) stopLogistic();
  else {
    document.getElementById('log-run-btn').textContent = 'Pause';
    logTimer = setInterval(stepLogistic, 65);
  }
}

function stopLogistic() {
  clearInterval(logTimer);
  logTimer = null;
  const button = document.getElementById('log-run-btn');
  if (button) button.textContent = 'Train';
}

function drawLogistic() {
  const { width: w, height: h } = logCanvas;
  logCtx.clearRect(0, 0, w, h);
  const cell = 8;
  for (let px = 0; px < w; px += cell) {
    for (let py = 0; py < h; py += cell) {
      const prob = predictLogistic(px / w, 1 - py / h);
      const label = prob >= 0.5 ? 1 : 0;
      logCtx.fillStyle = `${CLASS_COLORS[label]}28`;
      logCtx.fillRect(px, py, cell, cell);
    }
  }
  for (const p of logPoints) {
    logCtx.beginPath();
    logCtx.arc(p.x * w, (1 - p.y) * h, 5, 0, Math.PI * 2);
    logCtx.fillStyle = CLASS_COLORS[p.label];
    logCtx.fill();
    logCtx.strokeStyle = '#090d16';
    logCtx.lineWidth = 1.2;
    logCtx.stroke();
  }

  logCtx.fillStyle = CLASS_COLORS[0];
  logCtx.fillRect(w - 120, 14, 10, 10);
  logCtx.fillStyle = '#f8fafc';
  logCtx.font = '600 11px system-ui';
  logCtx.textAlign = 'left';
  logCtx.fillText('Stayed', w - 106, 23);
  logCtx.fillStyle = CLASS_COLORS[1];
  logCtx.fillRect(w - 120, 30, 10, 10);
  logCtx.fillStyle = '#f8fafc';
  logCtx.fillText('Churned', w - 106, 39);

  logCtx.fillStyle = '#94a3b8';
  logCtx.font = '600 11px system-ui';
  logCtx.textAlign = 'left';
  logCtx.fillText('Monthly Charges ($) →', 10, h - 10);
  logCtx.save();
  logCtx.translate(14, h - 20);
  logCtx.rotate(-Math.PI / 2);
  logCtx.fillText('Tenure (months) →', 0, 0);
  logCtx.restore();
}
