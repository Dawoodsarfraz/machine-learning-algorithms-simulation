/* ================= KNN SIMULATOR (Wine Quality Dataset) ================= */
const knnCanvas = document.getElementById('knn-canvas');
const knnCtx = knnCanvas.getContext('2d');
const KNN_COLORS = ['#38bdf8', '#fb7185', '#22c55e'];
const QUALITY_NAMES = ['Low', 'Medium', 'High'];

// Wine feature ranges
const WINE_RANGES = {
  acidity:  { min: 3.5, max: 10 },
  sugar:    { min: 0.5, max: 9 },
  alcohol:  { min: 8, max: 15 },
  pH:       { min: 2.8, max: 4.0 },
  sulfites: { min: 10, max: 80 }
};

// Fixed values for non-plotted features
const WINE_ACIDITY_MEAN = 6.7;
const WINE_PH_MEAN = 3.33;
const WINE_SULFITES_MEAN = 36;

let knnPoints = [];
let knnQuery = null;
let knnNeighbors = [];
let knnQueryAlcohol = 11.0;
let knnQuerySugar = 3.5;

function normalizeWineFeatures(row) {
  return {
    acidity:  (row.acidity - WINE_RANGES.acidity.min) / (WINE_RANGES.acidity.max - WINE_RANGES.acidity.min),
    sugar:    (row.sugar - WINE_RANGES.sugar.min) / (WINE_RANGES.sugar.max - WINE_RANGES.sugar.min),
    alcohol:  (row.alcohol - WINE_RANGES.alcohol.min) / (WINE_RANGES.alcohol.max - WINE_RANGES.alcohol.min),
    pH:       (row.pH - WINE_RANGES.pH.min) / (WINE_RANGES.pH.max - WINE_RANGES.pH.min),
    sulfites: (row.sulfites - WINE_RANGES.sulfites.min) / (WINE_RANGES.sulfites.max - WINE_RANGES.sulfites.min)
  };
}

function initKNNData() {
  const raw = generateWineData();
  knnPoints = raw.map((row, index) => ({
    raw: { acidity: row.acidity, sugar: row.sugar, alcohol: row.alcohol, pH: row.pH, sulfites: row.sulfites },
    quality: row.quality,
    index: index + 1,
    features: normalizeWineFeatures(row)
  }));
  resetKNNQuery();
}

function knnDistance(a, b) {
  const metric = document.getElementById('knn-metric').value;
  const da = a.acidity - b.acidity;
  const ds = a.sugar - b.sugar;
  const dal = a.alcohol - b.alcohol;
  const dp = a.pH - b.pH;
  const dsf = a.sulfites - b.sulfites;
  if (metric === 'manhattan') return Math.abs(da) + Math.abs(ds) + Math.abs(dal) + Math.abs(dp) + Math.abs(dsf);
  return Math.sqrt(da * da + ds * ds + dal * dal + dp * dp + dsf * dsf);
}

function predictKNN(queryFeatures, excludedIndex = -1) {
  const k = Number(document.getElementById('knn-k').value);
  knnNeighbors = knnPoints
    .filter(point => point.index !== excludedIndex)
    .map(point => ({ point, distance: knnDistance(queryFeatures, point.features) }))
    .sort((a, b) => a.distance - b.distance)
    .slice(0, k);

  const votes = [0, 0, 0];
  knnNeighbors.forEach(neighbor => votes[neighbor.point.quality]++);
  let prediction = 0;
  if (votes[1] > votes[prediction]) prediction = 1;
  if (votes[2] > votes[prediction]) prediction = 2;
  return { prediction, votes, neighbors: knnNeighbors };
}

function getCurrentQuery() {
  return normalizeWineFeatures({
    acidity: WINE_ACIDITY_MEAN,
    sugar: knnQuerySugar,
    alcohol: knnQueryAlcohol,
    pH: WINE_PH_MEAN,
    sulfites: WINE_SULFITES_MEAN
  });
}

function updateKNNQuery() {
  if (!knnPoints.length) initKNNData();
  knnQuery = getCurrentQuery();
  const result = predictKNN(knnQuery);
  document.getElementById('knn-prediction').textContent =
    `Quality: ${QUALITY_NAMES[result.prediction]}`;
  document.getElementById('knn-votes').textContent =
    `Low ${result.votes[0]} \u00b7 Medium ${result.votes[1]} \u00b7 High ${result.votes[2]} of ${result.neighbors.length}`;
  document.getElementById('knn-neighbors').textContent =
    result.neighbors.map((neighbor, rank) => {
      const p = neighbor.point;
      return `${rank + 1}. #${p.index}: Acid=${p.raw.acidity.toFixed(1)} Sugar=${p.raw.sugar.toFixed(1)} Alc=${p.raw.alcohol.toFixed(1)} pH=${p.raw.pH.toFixed(2)} Sulf=${p.raw.sulfites.toFixed(0)} \u2192 ${QUALITY_NAMES[p.quality]} (d=${neighbor.distance.toFixed(3)})`;
    }).join('\n');
  drawKNN();
}

function resetKNNQuery() {
  knnQueryAlcohol = 11.0;
  knnQuerySugar = 3.5;
  knnQuery = getCurrentQuery();
  updateKNNQuery();
}

function leaveOneOutAccuracy() {
  if (!knnPoints.length) return 0;
  let correct = 0;
  knnPoints.forEach(point => {
    const result = predictKNN(point.features, point.index);
    if (result.prediction === point.quality) correct++;
  });
  return Math.round(100 * correct / knnPoints.length);
}

function drawKNN() {
  const w = knnCanvas.width;
  const h = knnCanvas.height;
  const cell = 8;
  knnCtx.clearRect(0, 0, w, h);

  const acidityNorm = (WINE_ACIDITY_MEAN - WINE_RANGES.acidity.min) / (WINE_RANGES.acidity.max - WINE_RANGES.acidity.min);
  const pHNorm = (WINE_PH_MEAN - WINE_RANGES.pH.min) / (WINE_RANGES.pH.max - WINE_RANGES.pH.min);
  const sulfitesNorm = (WINE_SULFITES_MEAN - WINE_RANGES.sulfites.min) / (WINE_RANGES.sulfites.max - WINE_RANGES.sulfites.min);

  // X = alcohol, Y = sugar
  for (let px = 0; px < w; px += cell) {
    for (let py = 0; py < h; py += cell) {
      const alcoholNorm = px / w;
      const sugarNorm = 1 - py / h;
      const heatQuery = { acidity: acidityNorm, sugar: sugarNorm, alcohol: alcoholNorm, pH: pHNorm, sulfites: sulfitesNorm };
      const result = predictKNN(heatQuery);
      knnCtx.fillStyle = `${KNN_COLORS[result.prediction]}28`;
      knnCtx.fillRect(px, py, cell, cell);
    }
  }

  knnPoints.forEach(point => {
    const px = point.features.alcohol * w;
    const py = (1 - point.features.sugar) * h;
    knnCtx.beginPath();
    knnCtx.arc(px, py, 7, 0, Math.PI * 2);
    knnCtx.fillStyle = KNN_COLORS[point.quality];
    knnCtx.fill();
    knnCtx.strokeStyle = '#090d16';
    knnCtx.lineWidth = 1.5;
    knnCtx.stroke();
  });

  if (knnQuery) {
    const px = knnQuery.alcohol * w;
    const py = (1 - knnQuery.sugar) * h;
    predictKNN(knnQuery);
    knnNeighbors.forEach(neighbor => {
      const nx = neighbor.point.features.alcohol * w;
      const ny = (1 - neighbor.point.features.sugar) * h;
      knnCtx.beginPath();
      knnCtx.moveTo(px, py);
      knnCtx.lineTo(nx, ny);
      knnCtx.strokeStyle = `${KNN_COLORS[neighbor.point.quality]}aa`;
      knnCtx.lineWidth = 1.5;
      knnCtx.stroke();
      knnCtx.beginPath();
      knnCtx.arc(nx, ny, 10, 0, Math.PI * 2);
      knnCtx.strokeStyle = '#f8fafc';
      knnCtx.lineWidth = 2;
      knnCtx.stroke();
    });
    const result = predictKNN(knnQuery);
    knnCtx.beginPath();
    knnCtx.arc(px, py, 9, 0, Math.PI * 2);
    knnCtx.fillStyle = KNN_COLORS[result.prediction];
    knnCtx.fill();
    knnCtx.strokeStyle = '#f8fafc';
    knnCtx.lineWidth = 3;
    knnCtx.stroke();
  }

  // Axis labels
  knnCtx.fillStyle = '#94a3b8';
  knnCtx.font = '600 11px system-ui';
  knnCtx.textAlign = 'left';
  knnCtx.fillText('Alcohol 8%', 10, h - 12);
  knnCtx.textAlign = 'right';
  knnCtx.fillText('Alcohol 15%', w - 10, h - 12);
  knnCtx.textAlign = 'left';
  knnCtx.fillText('Sugar 9', 10, 18);
  knnCtx.fillText('Sugar 0.5', 10, h - 30);

  // Legend
  knnCtx.textAlign = 'right';
  for (let i = 0; i < 3; i++) {
    const lx = w - 10;
    const ly = 18 + i * 18;
    knnCtx.fillStyle = KNN_COLORS[i];
    knnCtx.beginPath();
    knnCtx.arc(lx - 55, ly - 4, 5, 0, Math.PI * 2);
    knnCtx.fill();
    knnCtx.fillStyle = '#94a3b8';
    knnCtx.fillText(QUALITY_NAMES[i], lx, ly);
  }

  document.getElementById('knn-accuracy').textContent = `${leaveOneOutAccuracy()}%`;
  document.getElementById('knn-count').textContent = knnPoints.length;
}

knnCanvas.addEventListener('click', event => {
  const rect = knnCanvas.getBoundingClientRect();
  const px = (event.clientX - rect.left) / rect.width;
  const py = (event.clientY - rect.top) / rect.height;
  knnQueryAlcohol = WINE_RANGES.alcohol.min + px * (WINE_RANGES.alcohol.max - WINE_RANGES.alcohol.min);
  knnQuerySugar = WINE_RANGES.sugar.min + (1 - py) * (WINE_RANGES.sugar.max - WINE_RANGES.sugar.min);
  updateKNNQuery();
});
