/* ================= LINEAR REGRESSION SIMULATOR (Salary Dataset) ================= */
const lrCanvas = document.getElementById('lr-canvas');
const lrCtx = lrCanvas.getContext('2d');
let lrPoints = [];
let lrWeight = 0;
let lrBias = 0.5;
let lrEpoch = 0;
let lrTimer = null;

const SALARY_EXP_MIN = 0.5, SALARY_EXP_MAX = 20;
const SALARY_VAL_MIN = 25000;
let SALARY_VAL_MAX = 130000;

function initLinearData() {
  stopLinear();
  const raw = generateSalaryData();
  const salaries = raw.map(r => r.salary);
  SALARY_VAL_MAX = Math.max(...salaries);
  lrPoints = raw.map(row => ({
    yearsExp: row.yearsExp,
    salary: row.salary,
    x: (row.yearsExp - SALARY_EXP_MIN) / (SALARY_EXP_MAX - SALARY_EXP_MIN),
    y: (row.salary - SALARY_VAL_MIN) / (SALARY_VAL_MAX - SALARY_VAL_MIN)
  }));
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
  const rangeS = SALARY_VAL_MAX - SALARY_VAL_MIN;
  const rangeE = SALARY_EXP_MAX - SALARY_EXP_MIN;
  const realSlope = lrWeight * rangeS / rangeE;
  const realIntercept = lrBias * rangeS + SALARY_VAL_MIN - realSlope * SALARY_EXP_MIN;
  document.getElementById('lr-model').textContent =
    `salary = ${realSlope.toFixed(0)} × years ${realIntercept < 0 ? '−' : '+'} ${Math.abs(realIntercept / 1000).toFixed(1)}k`;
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

  lrCtx.strokeStyle = '#1e293b';
  lrCtx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const gx = (i / 4) * w;
    const gy = (i / 4) * h;
    lrCtx.beginPath(); lrCtx.moveTo(gx, 0); lrCtx.lineTo(gx, h); lrCtx.stroke();
    lrCtx.beginPath(); lrCtx.moveTo(0, gy); lrCtx.lineTo(w, gy); lrCtx.stroke();
  }

  lrCtx.strokeStyle = '#475569';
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

  lrCtx.fillStyle = '#94a3b8';
  lrCtx.font = '600 11px system-ui';
  lrCtx.textAlign = 'left';
  lrCtx.fillText('Years Experience →', 10, h - 10);
  lrCtx.save();
  lrCtx.translate(14, h - 20);
  lrCtx.rotate(-Math.PI / 2);
  lrCtx.fillText('Salary →', 0, 0);
  lrCtx.restore();

  lrCtx.textAlign = 'center';
  lrCtx.fillText(`${SALARY_EXP_MIN}yr`, 10, h - 24);
  lrCtx.fillText(`${SALARY_EXP_MAX}yr`, w - 10, h - 24);
  lrCtx.textAlign = 'left';
  lrCtx.fillText(`${(SALARY_VAL_MIN / 1000).toFixed(0)}k`, 6, h - 6);
  lrCtx.fillText(`${(SALARY_VAL_MAX / 1000).toFixed(0)}k`, 6, 16);
}

lrCanvas.addEventListener('click', (e) => {
  const rect = lrCanvas.getBoundingClientRect();
  const nx = (e.clientX - rect.left) / rect.width;
  const ny = 1 - (e.clientY - rect.top) / rect.height;
  lrPoints.push({
    yearsExp: SALARY_EXP_MIN + nx * (SALARY_EXP_MAX - SALARY_EXP_MIN),
    salary: SALARY_VAL_MIN + ny * (SALARY_VAL_MAX - SALARY_VAL_MIN),
    x: nx,
    y: ny
  });
  updateLinear();
});
