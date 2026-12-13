const knnCanvas = document.getElementById('knn-canvas');
const knnCtx = knnCanvas.getContext('2d');
const KNN_COLORS = ['#38bdf8', '#fb7185'];
let knnPoints = [];
let knnQuery = null;
let knnNeighbors = [];

function knnOutlookValue(value) {
  return { Sunny: 0, Overcast: 0.5, Rain: 1 }[value];
}

function knnFeatureRow(row) {
  return {
    temperature: (row.temperature - 17.7) / (29.4 - 17.7),
    outlook: knnOutlookValue(row.outlook),
    humidity: row.humidity === 'Normal' ? 0 : 1,
    wind: row.wind === 'Weak' ? 0 : 1
  };
}

function initKNNData() {
  knnPoints = TENNIS_DATA.map((row, index) => ({
    ...row,
    index: index + 1,
    features: knnFeatureRow(row)
  }));
  resetKNNQuery();
}

function knnDistance(a, b) {
  const metric = document.getElementById('knn-metric').value;
  const dx = a.temperature - b.temperature;
  const doo = a.outlook - b.outlook;
  const dh = a.humidity - b.humidity;
  const dw = a.wind - b.wind;
  if (metric === 'manhattan') return Math.abs(dx) + Math.abs(doo) + Math.abs(dh) + Math.abs(dw);
  return Math.hypot(dx, doo, dh, dw);
}

function predictKNN(queryFeatures, excludedIndex = -1) {
  const k = Number(document.getElementById('knn-k').value);
  knnNeighbors = knnPoints
    .filter(point => point.index !== excludedIndex)
    .map(point => ({ point, distance: knnDistance(queryFeatures, point.features) }))
    .sort((a, b) => a.distance - b.distance)
    .slice(0, k);

  const votes = [0, 0];
  knnNeighbors.forEach(neighbor => votes[neighbor.point.tennis]++);
  return {
    prediction: votes[1] >= votes[0] ? 1 : 0,
    votes,
    neighbors: knnNeighbors
  };
}

function getCurrentQuery() {
  return {
    temperature: (Number(document.getElementById('knn-query-temp').value) - 17.7) / (29.4 - 17.7),
    outlook: knnOutlookValue(document.getElementById('knn-query-outlook').value),
    humidity: document.getElementById('knn-query-humidity').value === 'Normal' ? 0 : 1,
    wind: document.getElementById('knn-query-wind').value === 'Weak' ? 0 : 1
  };
}

function updateKNNQuery() {
  if (!knnPoints.length) initKNNData();
  knnQuery = getCurrentQuery();
  const result = predictKNN(knnQuery);
  document.getElementById('knn-prediction').textContent =
    `Play Tennis: ${result.prediction === 1 ? 'YES' : 'NO'}`;
  document.getElementById('knn-votes').textContent =
    `NO ${result.votes[0]} · YES ${result.votes[1]} of ${result.neighbors.length}`;
  document.getElementById('knn-neighbors').textContent =
    result.neighbors.map((neighbor, rank) => {
      const point = neighbor.point;
      return `${rank + 1}. Row ${point.index}: ${point.outlook}, ${point.temperature}°C, ${point.humidity}, ${point.wind} → ${point.tennis === 1 ? 'YES' : 'NO'} (${neighbor.distance.toFixed(3)})`;
    }).join('\n');
  drawKNN();
}

function resetKNNQuery() {
  document.getElementById('knn-query-temp').value = '23';
  document.getElementById('knn-query-temp-val').textContent = '23.0°C';
  document.getElementById('knn-query-outlook').value = 'Overcast';
  document.getElementById('knn-query-humidity').value = 'High';
  document.getElementById('knn-query-wind').value = 'Weak';
  knnQuery = getCurrentQuery();
  updateKNNQuery();
}

function leaveOneOutAccuracy() {
  if (!knnPoints.length) return 0;
  let correct = 0;
  knnPoints.forEach(point => {
    const result = predictKNN(point.features, point.index);
    if (result.prediction === point.tennis) correct++;
  });
  return Math.round(100 * correct / knnPoints.length);
}

function drawKNN() {
  const w = knnCanvas.width;
  const h = knnCanvas.height;
  const cell = 8;
  knnCtx.clearRect(0, 0, w, h);

  for (let px = 0; px < w; px += cell) {
    for (let py = 0; py < h; py += cell) {
      const temperature = (px / w);
      const humidity = 1 - py / h;
      const query = getCurrentQuery();
      query.temperature = temperature;
      query.humidity = humidity > 0.5 ? 1 : 0;
      const result = predictKNN(query);
      knnCtx.fillStyle = `${KNN_COLORS[result.prediction]}28`;
      knnCtx.fillRect(px, py, cell, cell);
    }
  }

  knnPoints.forEach(point => {
    const px = point.features.temperature * w;
    const py = (1 - point.features.humidity) * h;
    knnCtx.beginPath();
    knnCtx.arc(px, py, 7, 0, Math.PI * 2);
    knnCtx.fillStyle = KNN_COLORS[point.tennis];
    knnCtx.fill();
    knnCtx.strokeStyle = '#090d16';
    knnCtx.lineWidth = 1.5;
    knnCtx.stroke();
    knnCtx.fillStyle = '#f8fafc';
    knnCtx.font = '700 9px system-ui';
    knnCtx.textAlign = 'center';
    knnCtx.fillText(point.index, px, py + 3);
  });

  if (knnQuery) {
    const px = knnQuery.temperature * w;
    const py = (1 - knnQuery.humidity) * h;
    predictKNN(knnQuery);
    knnNeighbors.forEach(neighbor => {
      const nx = neighbor.point.features.temperature * w;
      const ny = (1 - neighbor.point.features.humidity) * h;
      knnCtx.beginPath();
      knnCtx.moveTo(px, py);
      knnCtx.lineTo(nx, ny);
      knnCtx.strokeStyle = `${KNN_COLORS[neighbor.point.tennis]}aa`;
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

  knnCtx.fillStyle = '#94a3b8';
  knnCtx.font = '600 11px system-ui';
  knnCtx.textAlign = 'left';
  knnCtx.fillText('17.7°C', 10, h - 12);
  knnCtx.textAlign = 'right';
  knnCtx.fillText('29.4°C', w - 10, h - 12);
  knnCtx.textAlign = 'left';
  knnCtx.fillText('Humidity: High', 10, 18);
  knnCtx.fillText('Humidity: Normal', 10, h - 30);

  document.getElementById('knn-accuracy').textContent = `${leaveOneOutAccuracy()}%`;
  document.getElementById('knn-count').textContent = knnPoints.length;
}

knnCanvas.addEventListener('click', event => {
  const rect = knnCanvas.getBoundingClientRect();
  const px = (event.clientX - rect.left) / rect.width;
  const py = (event.clientY - rect.top) / rect.height;
  const temperature = 17.7 + px * (29.4 - 17.7);
  const humidity = py < 0.5 ? 'High' : 'Normal';
  document.getElementById('knn-query-temp').value = temperature.toFixed(1);
  document.getElementById('knn-query-temp-val').textContent = `${temperature.toFixed(1)}°C`;
  document.getElementById('knn-query-humidity').value = humidity;
  updateKNNQuery();
});
