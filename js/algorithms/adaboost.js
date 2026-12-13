const adaboostCanvas = document.getElementById('adaboost-canvas');
const adaboostCtx = adaboostCanvas.getContext('2d');
let adaStumps = [];

function adaRows() {
  return TENNIS_DATA.map(row => ({
    temperature: row.temperature,
    outlook: row.outlook,
    humidity: row.humidity,
    wind: row.wind,
    y: row.tennis === 1 ? 1 : -1,
    x: (row.temperature - 17.7) / (29.4 - 17.7),
    plotY: row.humidity === 'Normal' ? 0.28 : 0.72
  }));
}

function adaMatches(row, stump) {
  if (stump.type === 'numeric') return row[stump.feature] <= stump.threshold;
  return stump.leftValues.has(row[stump.feature]);
}

function adaStumpPrediction(row, stump) {
  return adaMatches(row, stump) ? stump.leftPrediction : stump.rightPrediction;
}

function bestAdaStump(rows, weights) {
  const features = [
    ['temperature', 'numeric'],
    ['outlook', 'categorical'],
    ['humidity', 'categorical'],
    ['wind', 'categorical']
  ];
  let best = null;

  for (const [feature, type] of features) {
    if (type === 'numeric') {
      const sorted = [...rows].sort((a, b) => a[feature] - b[feature]);
      for (let i = 0; i < sorted.length - 1; i++) {
        if (sorted[i][feature] === sorted[i + 1][feature]) continue;
        const threshold = (sorted[i][feature] + sorted[i + 1][feature]) / 2;
        for (const leftPrediction of [-1, 1]) {
          const rightPrediction = -leftPrediction;
          let error = 0;
          rows.forEach((row, index) => {
            const prediction = row[feature] <= threshold ? leftPrediction : rightPrediction;
            if (prediction !== row.y) error += weights[index];
          });
          if (!best || error < best.error) {
            best = { feature, type, threshold, leftPrediction, rightPrediction, error };
          }
        }
      }
    } else {
      const values = [...new Set(rows.map(row => row[feature]))];
      for (let mask = 1; mask < (1 << values.length) - 1; mask++) {
        const leftValues = new Set(values.filter((_, index) => mask & (1 << index)));
        for (const leftPrediction of [-1, 1]) {
          const rightPrediction = -leftPrediction;
          let error = 0;
          rows.forEach((row, index) => {
            const prediction = leftValues.has(row[feature]) ? leftPrediction : rightPrediction;
            if (prediction !== row.y) error += weights[index];
          });
          if (!best || error < best.error) {
            best = { feature, type, leftValues, leftPrediction, rightPrediction, error };
          }
        }
      }
    }
  }
  return best;
}

function trainAdaBoost() {
  const rounds = Number(document.getElementById('adaboost-round').value);
  const rows = adaRows();
  let weights = rows.map(() => 1 / rows.length);
  adaStumps = [];

  for (let round = 0; round < rounds; round++) {
    const stump = bestAdaStump(rows, weights);
    if (!stump) break;
    stump.error = Math.max(stump.error, 1e-10);
    if (stump.error >= 0.5) break;
    stump.alpha = 0.5 * Math.log((1 - stump.error) / stump.error);
    adaStumps.push(stump);

    let weightSum = 0;
    weights = weights.map((weight, index) => {
      const prediction = adaStumpPrediction(rows[index], stump);
      const nextWeight = weight * Math.exp(-stump.alpha * rows[index].y * prediction);
      weightSum += nextWeight;
      return nextWeight;
    });
    weights = weights.map(weight => weight / weightSum);
  }
  drawAdaBoost();
  updateAdaMetrics();
}

function adaScore(row) {
  return adaStumps.reduce((score, stump) => score + stump.alpha * adaStumpPrediction(row, stump), 0);
}

function updateAdaMetrics() {
  const rows = adaRows();
  const correct = rows.filter(row => (adaScore(row) >= 0 ? 1 : 0) === (row.y === 1 ? 1 : 0)).length;
  document.getElementById('adaboost-accuracy').textContent =
    `${Math.round(100 * correct / rows.length)}%`;
  document.getElementById('adaboost-learners').textContent = adaStumps.length;
  document.getElementById('adaboost-rules').textContent = adaStumps.map((stump, index) => {
    const split = stump.type === 'numeric'
      ? `${stump.feature} <= ${stump.threshold.toFixed(1)}`
      : `${stump.feature} in {${[...stump.leftValues].join(', ')}}`;
    return `${index + 1}. ${split} · alpha=${stump.alpha.toFixed(3)}`;
  }).join('\n');
  drawAdaStructure();
}

function resetAdaBoost() {
  adaStumps = [];
  drawAdaBoost();
  drawAdaStructure();
  document.getElementById('adaboost-accuracy').textContent = '0%';
  document.getElementById('adaboost-learners').textContent = '0';
  document.getElementById('adaboost-rules').textContent = 'Press Train to build weighted weak learners.';
}

function drawAdaBoost() {
  const w = adaboostCanvas.width;
  const h = adaboostCanvas.height;
  const cell = 8;
  adaboostCtx.clearRect(0, 0, w, h);

  for (let px = 0; px < w; px += cell) {
    for (let py = 0; py < h; py += cell) {
      const row = {
        temperature: 17.7 + (px / w) * (29.4 - 17.7),
        outlook: 'Overcast',
        humidity: py / h < 0.5 ? 'Normal' : 'High',
        wind: 'Weak'
      };
      const score = adaScore(row);
      const label = score >= 0 ? 1 : 0;
      adaboostCtx.fillStyle = `${KNN_COLORS[label]}28`;
      adaboostCtx.fillRect(px, py, cell, cell);
    }
  }

  function adaSplitLabel(stump) {
    if (stump.type === 'numeric') {
      return `${stump.feature[0].toUpperCase()}${stump.feature.slice(1)} <= ${stump.threshold.toFixed(1)}`;
    }
    return `${stump.feature[0].toUpperCase()}${stump.feature.slice(1)} in {${[...stump.leftValues].join(', ')}}`;
  }

  function drawAdaStructure() {
    const canvas = document.getElementById('adaboost-structure-canvas');
    const ctx = canvas.getContext('2d');
    const rowHeight = 108;
    canvas.height = Math.max(360, adaStumps.length * rowHeight + 20);
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (!adaStumps.length) {
      ctx.fillStyle = '#94a3b8';
      ctx.textAlign = 'center';
      ctx.font = '600 14px system-ui';
      ctx.fillText('AdaBoost will display one stump per trained round', w / 2, h / 2);
      return;
    }

    adaStumps.forEach((stump, index) => {
      const centerX = w / 2;
      const rootY = 18 + index * rowHeight;
      const leafY = rootY + 62;

      ctx.beginPath();
      ctx.moveTo(centerX, rootY + 48);
      ctx.lineTo(centerX - 190, leafY);
      ctx.moveTo(centerX, rootY + 48);
      ctx.lineTo(centerX + 190, leafY);
      ctx.strokeStyle = '#64748b';
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = '#1e293b';
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.roundRect(centerX - 150, rootY, 300, 48, 8);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'center';
      ctx.font = '700 12px system-ui';
      ctx.fillText(`Round ${index + 1}: ${adaSplitLabel(stump)}`, centerX, rootY + 20);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px ui-monospace, monospace';
      ctx.fillText(`error=${stump.error.toFixed(3)}  alpha=${stump.alpha.toFixed(3)}`, centerX, rootY + 38);

      const leftLabel = stump.leftPrediction === 1 ? 'YES' : 'NO';
      const rightLabel = stump.rightPrediction === 1 ? 'YES' : 'NO';
      for (const [x, label, color] of [
        [centerX - 190, leftLabel, KNN_COLORS[leftLabel === 'YES' ? 1 : 0]],
        [centerX + 190, rightLabel, KNN_COLORS[rightLabel === 'YES' ? 1 : 0]]
      ]) {
        ctx.fillStyle = color + 'cc';
        ctx.strokeStyle = color;
        ctx.beginPath();
        ctx.roundRect(x - 54, leafY - 18, 108, 36, 8);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = '#f8fafc';
        ctx.font = '700 12px system-ui';
        ctx.fillText(`Play: ${label}`, x, leafY + 5);
      }

      ctx.fillStyle = '#94a3b8';
      ctx.font = '600 11px system-ui';
      ctx.fillText('IN group', (centerX - 95), rootY + 57);
      ctx.fillText('NOT IN', (centerX + 95), rootY + 57);
    });
  }

  for (const row of adaRows()) {
    adaboostCtx.beginPath();
    adaboostCtx.arc(row.x * w, (1 - row.plotY) * h, 6, 0, Math.PI * 2);
    adaboostCtx.fillStyle = KNN_COLORS[row.y === 1 ? 1 : 0];
    adaboostCtx.fill();
    adaboostCtx.strokeStyle = '#090d16';
    adaboostCtx.lineWidth = 1.2;
    adaboostCtx.stroke();
  }
}

function drawAdaStructure() {
  const canvas = document.getElementById('adaboost-structure-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const rowHeight = 108;
  canvas.height = Math.max(360, adaStumps.length * rowHeight + 20);
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!adaStumps.length) {
    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'center';
    ctx.font = '600 14px system-ui';
    ctx.fillText('AdaBoost will display one stump per trained round', canvas.width / 2, canvas.height / 2);
    return;
  }

  adaStumps.forEach((stump, index) => {
    const cx = canvas.width / 2;
    const rootY = 18 + index * rowHeight;
    const leafY = rootY + 62;
    const split = stump.type === 'numeric'
      ? `${stump.feature} <= ${stump.threshold.toFixed(1)}`
      : `${stump.feature} in {${[...stump.leftValues].join(', ')}}`;

    ctx.beginPath();
    ctx.moveTo(cx, rootY + 48);
    ctx.lineTo(cx - 190, leafY);
    ctx.moveTo(cx, rootY + 48);
    ctx.lineTo(cx + 190, leafY);
    ctx.strokeStyle = '#64748b';
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = '#1e293b';
    ctx.strokeStyle = '#38bdf8';
    ctx.beginPath();
    ctx.roundRect(cx - 150, rootY, 300, 48, 8);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#f8fafc';
    ctx.textAlign = 'center';
    ctx.font = '700 12px system-ui';
    ctx.fillText(`Round ${index + 1}: ${split}`, cx, rootY + 20);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '11px ui-monospace, monospace';
    ctx.fillText(`error=${stump.error.toFixed(3)}  alpha=${stump.alpha.toFixed(3)}`, cx, rootY + 38);

    [[cx - 190, stump.leftPrediction, 'IN'], [cx + 190, stump.rightPrediction, 'NOT IN']].forEach(([x, prediction, branch]) => {
      const label = prediction === 1 ? 'YES' : 'NO';
      const color = KNN_COLORS[prediction === 1 ? 1 : 0];
      ctx.fillStyle = color + 'cc';
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.roundRect(x - 54, leafY - 18, 108, 36, 8);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#f8fafc';
      ctx.font = '700 12px system-ui';
      ctx.fillText(`${branch}: Play ${label}`, x, leafY + 5);
    });
  });
}
