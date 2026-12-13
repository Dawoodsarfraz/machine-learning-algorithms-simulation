/* ================= 10. PCA DIMENSIONALITY REDUCTION SIMULATOR ================= */
const pcaCanvas = document.getElementById('pca-canvas');
const pcaCtx = pcaCanvas.getContext('2d');
let pcaPoints = [];
let pcaMean = { x: 0, y: 0 };
let pcaVector = { x: 1, y: 0 };

function initPCAData() {
  const correlation = Number(document.getElementById('pca-corr').value);
  const independentScale = Math.sqrt(1 - correlation * correlation);
  pcaPoints = Array.from({ length: 100 }, () => {
    const first = randNormal();
    const second = correlation * first + independentScale * randNormal();
    return { x: 0.5 + 0.17 * first, y: 0.5 + 0.17 * second };
  });
  calculatePCA();
}

function calculatePCA() {
  pcaMean = {
    x: pcaPoints.reduce((sum, p) => sum + p.x, 0) / pcaPoints.length,
    y: pcaPoints.reduce((sum, p) => sum + p.y, 0) / pcaPoints.length
  };
  const covarianceXX = pcaPoints.reduce((sum, p) => sum + (p.x - pcaMean.x) ** 2, 0) / pcaPoints.length;
  const covarianceYY = pcaPoints.reduce((sum, p) => sum + (p.y - pcaMean.y) ** 2, 0) / pcaPoints.length;
  const covarianceXY = pcaPoints.reduce((sum, p) => sum + (p.x - pcaMean.x) * (p.y - pcaMean.y), 0) / pcaPoints.length;
  const angle = 0.5 * Math.atan2(2 * covarianceXY, covarianceXX - covarianceYY);
  pcaVector = { x: Math.cos(angle), y: Math.sin(angle) };
  const root = Math.hypot((covarianceXX - covarianceYY) / 2, covarianceXY);
  const eigenvalue1 = Math.max(0, (covarianceXX + covarianceYY) / 2 + root);
  const eigenvalue2 = Math.max(0, (covarianceXX + covarianceYY) / 2 - root);
  const total = eigenvalue1 + eigenvalue2 || 1;
  document.getElementById('pca-variance').textContent = `${Math.round(100 * eigenvalue1 / total)}%`;
  document.getElementById('pca-variance2').textContent = `${Math.round(100 * eigenvalue2 / total)}%`;
  document.getElementById('pca-vector').textContent = `(${pcaVector.x.toFixed(2)}, ${pcaVector.y.toFixed(2)})`;
  drawPCA();
}

function drawPCA() {
  const { width: w, height: h } = pcaCanvas;
  pcaCtx.clearRect(0, 0, w, h);
  const projections = pcaPoints.map(p => {
    const offsetX = p.x - pcaMean.x;
    const offsetY = p.y - pcaMean.y;
    const score = offsetX * pcaVector.x + offsetY * pcaVector.y;
    return {
      x: pcaMean.x + score * pcaVector.x,
      y: pcaMean.y + score * pcaVector.y,
      score,
      source: p
    };
  });
  const extent = Math.max(...projections.map(p => Math.abs(p.score)), 0.05) * 1.15;
  const start = { x: pcaMean.x - extent * pcaVector.x, y: pcaMean.y - extent * pcaVector.y };
  const end = { x: pcaMean.x + extent * pcaVector.x, y: pcaMean.y + extent * pcaVector.y };
  pcaCtx.beginPath();
  pcaCtx.moveTo(start.x * w, (1 - start.y) * h);
  pcaCtx.lineTo(end.x * w, (1 - end.y) * h);
  pcaCtx.strokeStyle = '#f59e0b';
  pcaCtx.lineWidth = 2;
  pcaCtx.stroke();
  for (const projection of projections) {
    pcaCtx.beginPath();
    pcaCtx.moveTo(projection.source.x * w, (1 - projection.source.y) * h);
    pcaCtx.lineTo(projection.x * w, (1 - projection.y) * h);
    pcaCtx.strokeStyle = '#64748b';
    pcaCtx.lineWidth = 1;
    pcaCtx.stroke();
    pcaCtx.beginPath();
    pcaCtx.arc(projection.source.x * w, (1 - projection.source.y) * h, 4, 0, Math.PI * 2);
    pcaCtx.fillStyle = '#38bdf8';
    pcaCtx.fill();
    pcaCtx.beginPath();
    pcaCtx.arc(projection.x * w, (1 - projection.y) * h, 3.5, 0, Math.PI * 2);
    pcaCtx.fillStyle = '#f59e0b';
    pcaCtx.fill();
  }
}
