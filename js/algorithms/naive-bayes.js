/* ================= 6. GAUSSIAN NAIVE BAYES SIMULATOR ================= */
const bayesCanvas = document.getElementById('bayes-canvas');
const bayesCtx = bayesCanvas.getContext('2d');
let bayesPoints = [];
let bayesModel = null;

function initBayesData() {
  bayesPoints = makeBlobData(140, 0.13);
  fitBayes();
}

function fitBayes() {
  bayesModel = [0, 1].map(label => {
    const samples = bayesPoints.filter(p => p.label === label);
    const meanX = samples.reduce((sum, p) => sum + p.x, 0) / samples.length;
    const meanY = samples.reduce((sum, p) => sum + p.y, 0) / samples.length;
    const varianceX = samples.reduce((sum, p) => sum + (p.x - meanX) ** 2, 0) / samples.length + 1e-4;
    const varianceY = samples.reduce((sum, p) => sum + (p.y - meanY) ** 2, 0) / samples.length + 1e-4;
    return { meanX, meanY, varianceX, varianceY, prior: samples.length / bayesPoints.length };
  });
  const correct = bayesPoints.filter(p => predictBayes(p.x, p.y) === p.label).length;
  document.getElementById('bayes-accuracy').textContent = `${Math.round(100 * correct / bayesPoints.length)}%`;
  document.getElementById('bayes-count').textContent = bayesPoints.length;
  document.getElementById('bayes-means').textContent =
    `C0 (${bayesModel[0].meanX.toFixed(2)}, ${bayesModel[0].meanY.toFixed(2)}) · C1 (${bayesModel[1].meanX.toFixed(2)}, ${bayesModel[1].meanY.toFixed(2)})`;
  drawBayes();
}

function bayesLogLikelihood(model, x, y) {
  return Math.log(model.prior) -
    0.5 * (Math.log(model.varianceX) + (x - model.meanX) ** 2 / model.varianceX +
      Math.log(model.varianceY) + (y - model.meanY) ** 2 / model.varianceY);
}

function predictBayes(x, y) {
  return bayesLogLikelihood(bayesModel[1], x, y) > bayesLogLikelihood(bayesModel[0], x, y) ? 1 : 0;
}

function drawBayes() {
  if (!bayesModel) return;
  const { width: w, height: h } = bayesCanvas;
  for (let px = 0; px < w; px += 8) {
    for (let py = 0; py < h; py += 8) {
      const label = predictBayes(px / w, 1 - py / h);
      bayesCtx.fillStyle = `${CLASS_COLORS[label]}28`;
      bayesCtx.fillRect(px, py, 8, 8);
    }
  }
  for (const p of bayesPoints) {
    bayesCtx.beginPath();
    bayesCtx.arc(p.x * w, (1 - p.y) * h, 5, 0, Math.PI * 2);
    bayesCtx.fillStyle = CLASS_COLORS[p.label];
    bayesCtx.fill();
    bayesCtx.strokeStyle = '#090d16';
    bayesCtx.lineWidth = 1.2;
    bayesCtx.stroke();
  }
}
