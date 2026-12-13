/* ================= 3. LOGISTIC REGRESSION SIMULATOR ================= */
const logCanvas = document.getElementById('log-canvas');
const logCtx = logCanvas.getContext('2d');
const CLASS_COLORS = ['#38bdf8', '#fb7185'];
let logPoints = [];
let logWeights = [0, 0, 0, 0, 0];
let logEpoch = 0;
let logTimer = null;

function initLogisticData() {
  stopLogistic();
  logPoints = TENNIS_DATA.map(row => ({
    temperature: (row.temperature - 17.7) / (29.4 - 17.7),
    outlook: row.outlook === 'Sunny' ? 0 : row.outlook === 'Overcast' ? 0.5 : 1,
    humidity: row.humidity === 'Normal' ? 0 : 1,
    wind: row.wind === 'Weak' ? 0 : 1,
    x: (row.temperature - 17.7) / (29.4 - 17.7),
    y: row.humidity === 'Normal' ? 0.28 : 0.72,
    label: row.tennis
  }));
  resetLogistic();
}

function predictLogistic(x, y) {
  const outlook = 0.5;
  const wind = 0;
  return sigmoid(
    logWeights[0] * x +
    logWeights[1] * outlook +
    logWeights[2] * (y > 0.5 ? 1 : 0) +
    logWeights[3] * wind +
    logWeights[4]
  );
}

function stepLogistic() {
  if (!logPoints.length) return;
  const gradients = [0, 0, 0, 0, 0];
  for (const p of logPoints) {
    const features = [p.temperature, p.outlook, p.humidity, p.wind, 1];
    const score = features.reduce((sum, value, i) => sum + logWeights[i] * value, 0);
    const error = sigmoid(score) - p.label;
    features.forEach((value, i) => gradients[i] += error * value);
  }
  const rate = Number(document.getElementById('log-rate').value) / logPoints.length;
  logWeights = logWeights.map((weight, i) => weight - rate * gradients[i]);
  logEpoch++;
  updateLogistic();
}

function updateLogistic() {
  const correct = logPoints.filter(p => {
    const score = logWeights[0] * p.temperature +
      logWeights[1] * p.outlook +
      logWeights[2] * p.humidity +
      logWeights[3] * p.wind +
      logWeights[4];
    return Number(sigmoid(score) >= 0.5) === p.label;
  }).length;
  document.getElementById('log-epoch').textContent = logEpoch;
  document.getElementById('log-accuracy').textContent = `${Math.round(100 * correct / logPoints.length)}%`;
  document.getElementById('log-weights').textContent =
    `Temp ${logWeights[0].toFixed(2)} · Outlook ${logWeights[1].toFixed(2)} · Humidity ${logWeights[2].toFixed(2)} · Wind ${logWeights[3].toFixed(2)} · b ${logWeights[4].toFixed(2)}`;
  drawLogistic();
}

function resetLogistic() {
  stopLogistic();
  logWeights = [0, 0, 0, 0, 0];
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
  const cell = 8;
  for (let px = 0; px < w; px += cell) {
    for (let py = 0; py < h; py += cell) {
      const probability = predictLogistic(px / w, 1 - py / h);
      const red = Math.round(56 + probability * 195);
      const green = Math.round(189 - probability * 77);
      const blue = Math.round(248 - probability * 35);
      logCtx.fillStyle = `rgba(${red}, ${green}, ${blue}, 0.24)`;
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
}
