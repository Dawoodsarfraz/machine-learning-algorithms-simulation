const catboostCanvas = document.getElementById('catboost-canvas');
const catboostCtx = catboostCanvas.getContext('2d');
let catTrees = [];

function catRows() {
  return TENNIS_DATA.map(row => ({
    temperature: row.temperature,
    outlook: row.outlook,
    humidity: row.humidity,
    wind: row.wind,
    y: row.tennis,
    x: (row.temperature - 17.7) / (29.4 - 17.7),
    plotY: row.humidity === 'Normal' ? 0.28 : 0.72
  }));
}

function catMatches(row, stump) {
  if (stump.type === 'numeric') return row[stump.feature] <= stump.threshold;
  return stump.leftValues.has(row[stump.feature]);
}

function residualStump(rows, residuals) {
  const features = [
    ['temperature', 'numeric'],
    ['outlook', 'categorical'],
    ['humidity', 'categorical'],
    ['wind', 'categorical']
  ];
  let best = null;

  for (const [feature, type] of features) {
    if (type === 'numeric') {
      const sorted = rows.map((row, index) => ({ row, residual: residuals[index], index }))
        .sort((a, b) => a.row[feature] - b.row[feature]);
      for (let i = 0; i < sorted.length - 1; i++) {
        if (sorted[i].row[feature] === sorted[i + 1].row[feature]) continue;
        const threshold = (sorted[i].row[feature] + sorted[i + 1].row[feature]) / 2;
        const left = sorted.filter(item => item.row[feature] <= threshold);
        const right = sorted.filter(item => item.row[feature] > threshold);
        const leftValue = left.reduce((sum, item) => sum + item.residual, 0) / left.length;
        const rightValue = right.reduce((sum, item) => sum + item.residual, 0) / right.length;
        const loss = left.reduce((sum, item) => sum + (item.residual - leftValue) ** 2, 0) +
          right.reduce((sum, item) => sum + (item.residual - rightValue) ** 2, 0);
        if (!best || loss < best.loss) {
          best = { feature, type, threshold, leftValue, rightValue, loss };
        }
      }
    } else {
      const values = [...new Set(rows.map(row => row[feature]))];
      for (let mask = 1; mask < (1 << values.length) - 1; mask++) {
        const leftValues = new Set(values.filter((_, index) => mask & (1 << index)));
        const left = rows.map((row, index) => ({ row, residual: residuals[index], index }))
          .filter(item => leftValues.has(item.row[feature]));
        const right = rows.map((row, index) => ({ row, residual: residuals[index], index }))
          .filter(item => !leftValues.has(item.row[feature]));
        if (!left.length || !right.length) continue;
        const leftValue = left.reduce((sum, item) => sum + item.residual, 0) / left.length;
        const rightValue = right.reduce((sum, item) => sum + item.residual, 0) / right.length;
        const loss = left.reduce((sum, item) => sum + (item.residual - leftValue) ** 2, 0) +
          right.reduce((sum, item) => sum + (item.residual - rightValue) ** 2, 0);
        if (!best || loss < best.loss) {
          best = { feature, type, leftValues, leftValue, rightValue, loss };
        }
      }
    }
  }
  return best;
}

function catScore(row) {
  let score = 0;
  for (const tree of catTrees) {
    score += tree.leftValue;
  }
  // Recompute correctly: each stump stores a branch value for this row.
  score = 0;
  for (const tree of catTrees) {
    score += catMatches(row, tree) ? tree.leftValue : tree.rightValue;
  }
  return sigmoid(score);
}

function trainCatBoost() {
  const rounds = Number(document.getElementById('catboost-round').value);
  const learningRate = Number(document.getElementById('catboost-lr').value);
  const rows = catRows();
  let logits = rows.map(() => 0);
  catTrees = [];

  for (let round = 0; round < rounds; round++) {
    const residuals = rows.map((row, index) => row.y - sigmoid(logits[index]));
    const stump = residualStump(rows, residuals);
    if (!stump) break;
    catTrees.push(stump);
    rows.forEach((row, index) => {
      logits[index] += learningRate * (catMatches(row, stump) ? stump.leftValue : stump.rightValue);
    });
  }

  // Store learning rate in every stump for clear explanations and stable probability rendering.
  catTrees.forEach(tree => { tree.learningRate = learningRate; });
  drawCatBoost();
  updateCatMetrics();
}

function catProbability(row) {
  let logits = 0;
  for (const tree of catTrees) {
    logits += tree.learningRate * (catMatches(row, tree) ? tree.leftValue : tree.rightValue);
  }
  return sigmoid(logits);
}

function updateCatMetrics() {
  const rows = catRows();
  const correct = rows.filter(row => Number(catProbability(row) >= 0.5) === row.y).length;
  document.getElementById('catboost-accuracy').textContent =
    `${Math.round(100 * correct / rows.length)}%`;
  document.getElementById('catboost-trees').textContent = catTrees.length;
  document.getElementById('catboost-rules').textContent = catTrees.map((tree, index) => {
    const split = tree.type === 'numeric'
      ? `${tree.feature} <= ${tree.threshold.toFixed(1)}`
      : `${tree.feature} in {${[...tree.leftValues].join(', ')}}`;
    return `${index + 1}. ${split} · residual split loss=${tree.loss.toFixed(3)}`;
  }).join('\n');
  drawCatStructure();
}

function resetCatBoost() {
  catTrees = [];
  drawCatBoost();
  drawCatStructure();
  document.getElementById('catboost-accuracy').textContent = '0%';
  document.getElementById('catboost-trees').textContent = '0';
  document.getElementById('catboost-rules').textContent = 'Press Train to build residual trees.';
}

function drawCatBoost() {
  const w = catboostCanvas.width;
  const h = catboostCanvas.height;
  const cell = 8;
  catboostCtx.clearRect(0, 0, w, h);

  for (let px = 0; px < w; px += cell) {
    for (let py = 0; py < h; py += cell) {
      const row = {
        temperature: 17.7 + (px / w) * (29.4 - 17.7),
        outlook: 'Overcast',
        humidity: py / h < 0.5 ? 'Normal' : 'High',
        wind: 'Weak'
      };
      const probability = catProbability(row);
      const label = probability >= 0.5 ? 1 : 0;
      catboostCtx.fillStyle = `${KNN_COLORS[label]}28`;
      catboostCtx.fillRect(px, py, cell, cell);
    }
  }

  function catSplitLabel(tree) {
    if (tree.type === 'numeric') {
      return `${tree.feature[0].toUpperCase()}${tree.feature.slice(1)} <= ${tree.threshold.toFixed(1)}`;
    }
    return `${tree.feature[0].toUpperCase()}${tree.feature.slice(1)} in {${[...tree.leftValues].join(', ')}}`;
  }

  function drawCatStructure() {
    const canvas = document.getElementById('catboost-structure-canvas');
    const ctx = canvas.getContext('2d');
    const rowHeight = 108;
    canvas.height = Math.max(360, catTrees.length * rowHeight + 20);
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (!catTrees.length) {
      ctx.fillStyle = '#94a3b8';
      ctx.textAlign = 'center';
      ctx.font = '600 14px system-ui';
      ctx.fillText('CatBoost will display one residual tree per boosting round', w / 2, h / 2);
      return;
    }

    catTrees.forEach((tree, index) => {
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
      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.roundRect(centerX - 150, rootY, 300, 48, 8);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'center';
      ctx.font = '700 12px system-ui';
      ctx.fillText(`Residual Tree ${index + 1}: ${catSplitLabel(tree)}`, centerX, rootY + 20);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px ui-monospace, monospace';
      ctx.fillText(`loss=${tree.loss.toFixed(3)}  lr=${tree.learningRate.toFixed(2)}`, centerX, rootY + 38);

      for (const [x, value, label] of [
        [centerX - 190, tree.leftValue, 'IN'],
        [centerX + 190, tree.rightValue, 'OUT']
      ]) {
        ctx.fillStyle = '#334155';
        ctx.strokeStyle = '#22c55e';
        ctx.beginPath();
        ctx.roundRect(x - 64, leafY - 18, 128, 36, 8);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = '#f8fafc';
        ctx.font = '700 11px system-ui';
        ctx.fillText(`${label}: residual ${value >= 0 ? '+' : ''}${value.toFixed(3)}`, x, leafY + 5);
      }

      ctx.fillStyle = '#94a3b8';
      ctx.font = '600 11px system-ui';
      ctx.fillText('IN group', centerX - 95, rootY + 57);
      ctx.fillText('OUT group', centerX + 95, rootY + 57);
    });
  }

  for (const row of catRows()) {
    catboostCtx.beginPath();
    catboostCtx.arc(row.x * w, (1 - row.plotY) * h, 6, 0, Math.PI * 2);
    catboostCtx.fillStyle = KNN_COLORS[row.y];
    catboostCtx.fill();
    catboostCtx.strokeStyle = '#090d16';
    catboostCtx.lineWidth = 1.2;
    catboostCtx.stroke();
  }
}

function drawCatStructure() {
  const canvas = document.getElementById('catboost-structure-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const rowHeight = 108;
  canvas.height = Math.max(360, catTrees.length * rowHeight + 20);
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!catTrees.length) {
    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'center';
    ctx.font = '600 14px system-ui';
    ctx.fillText('CatBoost will display one residual tree per boosting round', canvas.width / 2, canvas.height / 2);
    return;
  }

  catTrees.forEach((tree, index) => {
    const cx = canvas.width / 2;
    const rootY = 18 + index * rowHeight;
    const leafY = rootY + 62;
    const split = tree.type === 'numeric'
      ? `${tree.feature} <= ${tree.threshold.toFixed(1)}`
      : `${tree.feature} in {${[...tree.leftValues].join(', ')}}`;

    ctx.beginPath();
    ctx.moveTo(cx, rootY + 48);
    ctx.lineTo(cx - 190, leafY);
    ctx.moveTo(cx, rootY + 48);
    ctx.lineTo(cx + 190, leafY);
    ctx.strokeStyle = '#64748b';
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = '#1e293b';
    ctx.strokeStyle = '#22c55e';
    ctx.beginPath();
    ctx.roundRect(cx - 150, rootY, 300, 48, 8);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#f8fafc';
    ctx.textAlign = 'center';
    ctx.font = '700 12px system-ui';
    ctx.fillText(`Residual Tree ${index + 1}: ${split}`, cx, rootY + 20);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '11px ui-monospace, monospace';
    ctx.fillText(`loss=${tree.loss.toFixed(3)}  lr=${tree.learningRate.toFixed(2)}`, cx, rootY + 38);

    [[cx - 190, tree.leftValue, 'IN'], [cx + 190, tree.rightValue, 'OUT']].forEach(([x, value, branch]) => {
      ctx.fillStyle = '#334155';
      ctx.strokeStyle = '#22c55e';
      ctx.beginPath();
      ctx.roundRect(x - 64, leafY - 18, 128, 36, 8);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#f8fafc';
      ctx.font = '700 11px system-ui';
      ctx.fillText(`${branch}: residual ${value >= 0 ? '+' : ''}${value.toFixed(3)}`, x, leafY + 5);
    });
  });
}
