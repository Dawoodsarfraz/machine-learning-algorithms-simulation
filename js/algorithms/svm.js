/* ================= SVM SIMULATOR (Credit Risk Dataset) ================= */
/* Supports 2–4 classes using one-vs-one linear SVM */
const svmCanvas = document.getElementById('svm-canvas');
const svmCtx = svmCanvas.getContext('2d');
let svmPoints = [];
let svmClassifiers = []; // array of { classA, classB, wx, wy, bias }
let svmNumClasses = 2;

const SVM_CLASS_COLORS = ['#38bdf8', '#fb7185', '#22c55e', '#f59e0b'];
const SVM_CLASS_NAMES = ['Low Risk', 'High Risk', 'Medium Risk', 'Very High Risk'];

function initSVMData() {
  svmNumClasses = Number(document.getElementById('svm-classes').value);
  const raw = generateCreditDataMulti(svmNumClasses);
  svmPoints = raw.map(row => ({
    x: row.x,
    y: row.y,
    label: row.risk
  }));
  svmClassifiers = [];
  document.getElementById('svm-model').textContent = 'Not trained';
  document.getElementById('svm-support').textContent = '0';
  document.getElementById('svm-accuracy').textContent = '0%';
  drawSVM();
}

/* Train one binary SVM for class A vs class B */
function trainBinarySVM(points, classA, classB, c) {
  const subset = points.filter(p => p.label === classA || p.label === classB);
  if (subset.length < 2) return { classA, classB, wx: 0, wy: 0, bias: 0 };
  let wx = 0, wy = 0, bias = 0;
  const n = subset.length;
  for (let epoch = 0; epoch < 800; epoch++) {
    let gx = wx * 0.01, gy = wy * 0.01, gb = 0;
    for (const p of subset) {
      const target = p.label === classA ? 1 : -1;
      const score = wx * (p.x - 0.5) + wy * (p.y - 0.5) + bias;
      if (target * score < 1) {
        gx -= c * target * (p.x - 0.5) / n;
        gy -= c * target * (p.y - 0.5) / n;
        gb -= c * target / n;
      }
    }
    const rate = 0.08 / Math.sqrt(1 + epoch / 100);
    wx -= rate * gx;
    wy -= rate * gy;
    bias -= rate * gb;
  }
  return { classA, classB, wx, wy, bias };
}

function svmClassifierScore(clf, x, y) {
  return clf.wx * (x - 0.5) + clf.wy * (y - 0.5) + clf.bias;
}

/* Predict using one-vs-one voting */
function svmPredict(x, y) {
  if (!svmClassifiers.length) return 0;
  const votes = new Array(svmNumClasses).fill(0);
  for (const clf of svmClassifiers) {
    const score = svmClassifierScore(clf, x, y);
    if (score >= 0) votes[clf.classA]++;
    else votes[clf.classB]++;
  }
  return votes.indexOf(Math.max(...votes));
}

function trainSVM() {
  const c = Number(document.getElementById('svm-c').value);
  svmClassifiers = [];
  // Build one-vs-one classifiers
  for (let a = 0; a < svmNumClasses; a++) {
    for (let b = a + 1; b < svmNumClasses; b++) {
      svmClassifiers.push(trainBinarySVM(svmPoints, a, b, c));
    }
  }
  // Count support vectors
  let totalSV = 0;
  for (const clf of svmClassifiers) {
    const subset = svmPoints.filter(p => p.label === clf.classA || p.label === clf.classB);
    totalSV += subset.filter(p => {
      const target = p.label === clf.classA ? 1 : -1;
      return Math.abs(1 - target * svmClassifierScore(clf, p.x, p.y)) < 0.15;
    }).length;
  }
  const correct = svmPoints.filter(p => svmPredict(p.x, p.y) === p.label).length;
  document.getElementById('svm-support').textContent = totalSV;
  document.getElementById('svm-accuracy').textContent = `${Math.round(100 * correct / svmPoints.length)}%`;
  // Display all decision functions
  document.getElementById('svm-model').textContent = svmClassifiers.map(clf =>
    `${SVM_CLASS_NAMES[clf.classA]} vs ${SVM_CLASS_NAMES[clf.classB]}: ${clf.wx.toFixed(2)}x + ${clf.wy.toFixed(2)}y + ${clf.bias.toFixed(2)} = 0`
  ).join('\n');
  drawSVM();
}

function drawSVM() {
  const { width: w, height: h } = svmCanvas;
  svmCtx.clearRect(0, 0, w, h);
  // Decision region background
  const step = 5;
  for (let px = 0; px < w; px += step) {
    for (let py = 0; py < h; py += step) {
      const predicted = svmPredict(px / w, 1 - py / h);
      svmCtx.fillStyle = `${SVM_CLASS_COLORS[predicted]}28`;
      svmCtx.fillRect(px, py, step, step);
    }
  }
  // Draw decision boundaries (where classifier score ≈ 0)
  if (svmClassifiers.length) {
    svmCtx.lineWidth = 2;
    const boundaryColors = ['#f8fafc', '#facc15', '#a855f7', '#14b8a6', '#ec4899', '#eab308'];
    svmClassifiers.forEach((clf, ci) => {
      svmCtx.strokeStyle = boundaryColors[ci % boundaryColors.length];
      svmCtx.setLineDash([6, 3]);
      svmCtx.beginPath();
      let started = false;
      for (let px = 0; px < w; px += 2) {
        const nx = px / w;
        // solve: wx*(nx-0.5) + wy*(ny-0.5) + bias = 0 for ny
        if (Math.abs(clf.wy) > 0.001) {
          const ny = 0.5 - (clf.wx * (nx - 0.5) + clf.bias) / clf.wy;
          const canvasY = (1 - ny) * h;
          if (ny >= 0 && ny <= 1) {
            if (!started) { svmCtx.moveTo(px, canvasY); started = true; }
            else svmCtx.lineTo(px, canvasY);
          }
        }
      }
      svmCtx.stroke();
      svmCtx.setLineDash([]);
    });
  }
  // Data points
  for (const p of svmPoints) {
    const x = p.x * w, y = (1 - p.y) * h;
    svmCtx.beginPath();
    svmCtx.arc(x, y, 5, 0, Math.PI * 2);
    svmCtx.fillStyle = SVM_CLASS_COLORS[p.label];
    svmCtx.fill();
    // Highlight support vectors with white stroke
    let isSV = false;
    if (svmClassifiers.length) {
      for (const clf of svmClassifiers) {
        if (p.label !== clf.classA && p.label !== clf.classB) continue;
        const target = p.label === clf.classA ? 1 : -1;
        if (Math.abs(1 - target * svmClassifierScore(clf, p.x, p.y)) < 0.15) { isSV = true; break; }
      }
    }
    svmCtx.strokeStyle = isSV ? '#ffffff' : '#090d16';
    svmCtx.lineWidth = 2;
    svmCtx.stroke();
  }
  // Axis labels
  svmCtx.fillStyle = '#94a3b8';
  svmCtx.font = '600 11px system-ui';
  svmCtx.textAlign = 'left';
  svmCtx.fillText('Credit Score →', 10, h - 10);
  svmCtx.save();
  svmCtx.translate(14, h - 20);
  svmCtx.rotate(-Math.PI / 2);
  svmCtx.fillText('Debt Ratio →', 0, 0);
  svmCtx.restore();
  // Legend
  for (let c = 0; c < svmNumClasses; c++) {
    svmCtx.fillStyle = SVM_CLASS_COLORS[c];
    svmCtx.fillRect(w - 130, 14 + c * 18, 10, 10);
    svmCtx.fillStyle = '#f8fafc';
    svmCtx.font = '600 11px system-ui';
    svmCtx.fillText(SVM_CLASS_NAMES[c], w - 116, 23 + c * 18);
  }
}
