/* ================= 2. LINEAR REGRESSION SIMULATOR ================= */
const lrCanvas = document.getElementById('lr-canvas');
const lrCtx = lrCanvas.getContext('2d');
let lrPoints = [];
let lrWeight = 0;
let lrBias = 0.5;
let lrEpoch = 0;
let lrTimer = null;

function initLinearData() {
  stopLinear();
  lrPoints = Array.from({ length: 42 }, () => {
    const x = 0.06 + Math.random() * 0.88;
    return { x, y: Math.max(0.05, Math.min(0.95, 0.16 + 0.68 * x + randNormal(0, 0.09))) };
  });
  resetLinear();
}

function linearMSE() {
  if (!lrPoints.length) return 0;
  return lrPoints.reduce((sum, p) => sum + (lrWeight * p.x + lrBias - p.y) ** 2, 0) / lrPoints.length;
}

function stepLinear() {
  if (!lrPoints.length) return;
  let dw = 0, db = 0;
  for (const p of lrPoints) {
    const error = lrWeight * p.x + lrBias - p.y;
    dw += error * p.x;
    db += error;
  }
  const rate = Number(document.getElementById('lr-rate').value);
  lrWeight -= rate * 2 * dw / lrPoints.length;
  lrBias -= rate * 2 * db / lrPoints.length;
  lrEpoch++;
  updateLinear();
}

function updateLinear() {
  document.getElementById('lr-epoch').textContent = lrEpoch;
  document.getElementById('lr-mse').textContent = linearMSE().toFixed(4);
  document.getElementById('lr-model').textContent = `y = ${lrWeight.toFixed(3)}x ${lrBias < 0 ? '−' : '+'} ${Math.abs(lrBias).toFixed(3)}`;
  drawLinear();
}

function resetLinear() {
  stopLinear();
  lrWeight = 0;
  lrBias = 0.5;
  lrEpoch = 0;
  updateLinear();
}

function toggleLinear() {
  if (lrTimer) stopLinear();
  else {
    document.getElementById('lr-run-btn').textContent = 'Pause';
    lrTimer = setInterval(stepLinear, 80);
  }
}

function stopLinear() {
  clearInterval(lrTimer);
  lrTimer = null;
  const button = document.getElementById('lr-run-btn');
  if (button) button.textContent = 'Train';
}

function drawLinear() {
  const { width: w, height: h } = lrCanvas;
  lrCtx.clearRect(0, 0, w, h);
  lrCtx.strokeStyle = '#334155';
  lrCtx.lineWidth = 1;
  lrCtx.beginPath();
  lrCtx.moveTo(0, h - 1); lrCtx.lineTo(w, h - 1);
  lrCtx.moveTo(1, 0); lrCtx.lineTo(1, h);
  lrCtx.stroke();
  lrCtx.beginPath();
  lrCtx.moveTo(0, h - lrBias * h);
  lrCtx.lineTo(w, h - (lrWeight + lrBias) * h);
  lrCtx.strokeStyle = '#f59e0b';
  lrCtx.lineWidth = 3;
  lrCtx.stroke();
  for (const p of lrPoints) {
    lrCtx.beginPath();
    lrCtx.arc(p.x * w, (1 - p.y) * h, 5, 0, Math.PI * 2);
    lrCtx.fillStyle = '#38bdf8';
    lrCtx.fill();
    lrCtx.strokeStyle = '#090d16';
    lrCtx.lineWidth = 1.2;
    lrCtx.stroke();
  }
}

lrCanvas.addEventListener('click', (e) => {
  const rect = lrCanvas.getBoundingClientRect();
  lrPoints.push({
    x: (e.clientX - rect.left) / rect.width,
    y: 1 - (e.clientY - rect.top) / rect.height
  });
  updateLinear();
});
