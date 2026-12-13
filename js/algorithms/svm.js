/* ================= 5. SUPPORT VECTOR MACHINE SIMULATOR ================= */
const svmCanvas = document.getElementById('svm-canvas');
const svmCtx = svmCanvas.getContext('2d');
let svmPoints = [];
let svmModel = { wx: 0, wy: 0, bias: 0 };

function makeBlobData(count = 120, spread = 0.09) {
  return Array.from({ length: count }, (_, i) => {
    const label = i % 2;
    const center = label === 0 ? 0.32 : 0.68;
    return {
      x: Math.max(0.06, Math.min(0.94, center + randNormal(0, spread))),
      y: Math.max(0.06, Math.min(0.94, center + randNormal(0, spread))),
      label
    };
  });
}

function initSVMData() {
  svmPoints = makeBlobData();
  svmModel = { wx: 0, wy: 0, bias: 0 };
  document.getElementById('svm-model').textContent = 'Not trained';
  document.getElementById('svm-support').textContent = '0';
  document.getElementById('svm-accuracy').textContent = '0%';
  drawSVM();
}

function svmScore(x, y) {
  return svmModel.wx * (x - 0.5) + svmModel.wy * (y - 0.5) + svmModel.bias;
}

function trainSVM() {
  const c = Number(document.getElementById('svm-c').value);
  const n = svmPoints.length;
  for (let epoch = 0; epoch < 700; epoch++) {
    let gradX = svmModel.wx * 0.01;
    let gradY = svmModel.wy * 0.01;
    let gradB = 0;
    for (const p of svmPoints) {
      const target = p.label ? 1 : -1;
      if (target * svmScore(p.x, p.y) < 1) {
        gradX -= c * target * (p.x - 0.5) / n;
        gradY -= c * target * (p.y - 0.5) / n;
        gradB -= c * target / n;
      }
    }
    const rate = 0.08 / Math.sqrt(1 + epoch / 100);
    svmModel.wx -= rate * gradX;
    svmModel.wy -= rate * gradY;
    svmModel.bias -= rate * gradB;
  }
  const support = svmPoints.filter(p => Math.abs(1 - (p.label ? 1 : -1) * svmScore(p.x, p.y)) < 0.12).length;
  const correct = svmPoints.filter(p => Number(svmScore(p.x, p.y) >= 0) === p.label).length;
  document.getElementById('svm-support').textContent = support;
  document.getElementById('svm-accuracy').textContent = `${Math.round(100 * correct / svmPoints.length)}%`;
  document.getElementById('svm-model').textContent =
    `${svmModel.wx.toFixed(2)}(x−0.5) + ${svmModel.wy.toFixed(2)}(y−0.5) + ${svmModel.bias.toFixed(2)} = 0`;
  drawSVM();
}

function drawSVM() {
  const { width: w, height: h } = svmCanvas;
  for (let px = 0; px < w; px += 8) {
    for (let py = 0; py < h; py += 8) {
      const positive = svmScore(px / w, 1 - py / h) >= 0;
      svmCtx.fillStyle = `${CLASS_COLORS[Number(positive)]}24`;
      svmCtx.fillRect(px, py, 8, 8);
    }
  }
  for (const p of svmPoints) {
    const x = p.x * w, y = (1 - p.y) * h;
    svmCtx.beginPath();
    svmCtx.arc(x, y, 5, 0, Math.PI * 2);
    svmCtx.fillStyle = CLASS_COLORS[p.label];
    svmCtx.fill();
    svmCtx.strokeStyle = Math.abs(1 - (p.label ? 1 : -1) * svmScore(p.x, p.y)) < 0.12 ? '#ffffff' : '#090d16';
    svmCtx.lineWidth = 2;
    svmCtx.stroke();
  }
}
