/* ================= CATBOOST SIMULATOR (Patient Diagnosis Dataset) ================= */
/* Gradient boosted multi-level decision trees with residual fitting */
let catTrees = [];
let catData = null;

const CAT_FEATURES = [
  ['temperature', 'numeric'], ['age', 'numeric'],
  ['bloodPressure', 'categorical'], ['cough', 'categorical'],
  ['fatigue', 'categorical'], ['headache', 'categorical']
];

function catRows() {
  if (!catData) catData = generatePatientData();
  return catData.map(row => ({
    temperature: row.temperature,
    bloodPressure: row.bloodPressure,
    cough: row.cough,
    fatigue: row.fatigue,
    headache: row.headache,
    age: row.age,
    y: row.sick
  }));
}

function catNodeMatches(row, node) {
  if (node.type === 'numeric') return row[node.feature] <= node.threshold;
  return node.leftValues.has(row[node.feature]);
}

/* Build a residual tree of given depth */
function buildCatResidualTree(rows, residuals, indices, depth, maxDepth) {
  const myResiduals = indices.map(i => residuals[i]);
  const value = myResiduals.reduce((a, b) => a + b, 0) / myResiduals.length;
  const posCount = indices.filter(i => rows[i].y === 1).length;
  const node = { value, sampleCount: indices.length, depth, sampleIds: indices, samples: indices.map(i => rows[i]), positiveCount: posCount };

  if (depth >= maxDepth || indices.length < 4) return node;

  let bestGain = -Infinity, bestSplit = null;
  const parentLoss = myResiduals.reduce((sum, r) => sum + (r - value) ** 2, 0);

  for (const [feature, type] of CAT_FEATURES) {
    if (type === 'numeric') {
      const sorted = indices.map(i => ({ i, val: rows[i][feature], r: residuals[i] }))
        .sort((a, b) => a.val - b.val);
      for (let k = 0; k < sorted.length - 1; k++) {
        if (sorted[k].val === sorted[k + 1].val) continue;
        const threshold = (sorted[k].val + sorted[k + 1].val) / 2;
        const left = sorted.filter(s => s.val <= threshold);
        const right = sorted.filter(s => s.val > threshold);
        if (!left.length || !right.length) continue;
        const lMean = left.reduce((s, x) => s + x.r, 0) / left.length;
        const rMean = right.reduce((s, x) => s + x.r, 0) / right.length;
        const childLoss = left.reduce((s, x) => s + (x.r - lMean) ** 2, 0) +
          right.reduce((s, x) => s + (x.r - rMean) ** 2, 0);
        const gain = parentLoss - childLoss;
        if (gain > bestGain)
          bestSplit = { feature, type, threshold, leftIdx: left.map(s => s.i), rightIdx: right.map(s => s.i) };
        bestGain = Math.max(bestGain, gain);
      }
    } else {
      const values = [...new Set(indices.map(i => rows[i][feature]))];
      if (values.length < 2) continue;
      for (let mask = 1; mask < (1 << values.length) - 1; mask++) {
        const leftValues = new Set(values.filter((_, j) => mask & (1 << j)));
        const left = indices.filter(i => leftValues.has(rows[i][feature]));
        const right = indices.filter(i => !leftValues.has(rows[i][feature]));
        if (!left.length || !right.length) continue;
        const lResids = left.map(i => residuals[i]);
        const rResids = right.map(i => residuals[i]);
        const lMean = lResids.reduce((a, b) => a + b, 0) / lResids.length;
        const rMean = rResids.reduce((a, b) => a + b, 0) / rResids.length;
        const childLoss = lResids.reduce((s, r) => s + (r - lMean) ** 2, 0) +
          rResids.reduce((s, r) => s + (r - rMean) ** 2, 0);
        const gain = parentLoss - childLoss;
        if (gain > bestGain)
          bestSplit = { feature, type, leftValues, leftIdx: left, rightIdx: right };
        bestGain = Math.max(bestGain, gain);
      }
    }
  }

  if (!bestSplit || bestGain <= 0) return node;
  node.feature = bestSplit.feature;
  node.type = bestSplit.type;
  node.threshold = bestSplit.threshold;
  node.leftValues = bestSplit.leftValues;
  node.splitLabel = bestSplit.type === 'numeric'
    ? `${featureLabel(bestSplit.feature)} \u2264 ${bestSplit.threshold.toFixed(1)}`
    : `${featureLabel(bestSplit.feature)} \u2208 {${[...bestSplit.leftValues].join(', ')}}`;
  node.left = buildCatResidualTree(rows, residuals, bestSplit.leftIdx, depth + 1, maxDepth);
  node.right = buildCatResidualTree(rows, residuals, bestSplit.rightIdx, depth + 1, maxDepth);
  return node;
}

function catTreePredict(node, row) {
  if (!node.feature) return node.value;
  const goLeft = node.type === 'numeric'
    ? row[node.feature] <= node.threshold
    : node.leftValues.has(row[node.feature]);
  return goLeft ? catTreePredict(node.left, row) : catTreePredict(node.right, row);
}

function trainCatBoost() {
  const rounds = Number(document.getElementById('catboost-round').value);
  const learningRate = Number(document.getElementById('catboost-lr').value);
  const treeDepth = Number(document.getElementById('catboost-depth').value);
  const rows = catRows();
  let logits = rows.map(() => 0);
  catTrees = [];

  for (let round = 0; round < rounds; round++) {
    const residuals = rows.map((row, i) => row.y - sigmoid(logits[i]));
    const indices = rows.map((_, i) => i);
    const tree = buildCatResidualTree(rows, residuals, indices, 0, treeDepth);
    if (!tree.feature && catTrees.length > 0) break; // no useful split
    tree.learningRate = learningRate;
    catTrees.push(tree);
    rows.forEach((row, i) => {
      logits[i] += learningRate * catTreePredict(tree, row);
    });
  }
  updateCatMetrics();
}

function catProbability(row) {
  let logit = 0;
  for (const tree of catTrees) logit += tree.learningRate * catTreePredict(tree, row);
  return sigmoid(logit);
}

function updateCatMetrics() {
  const rows = catRows();
  const correct = rows.filter(row => Number(catProbability(row) >= 0.5) === row.y).length;
  document.getElementById('catboost-accuracy').textContent = `${Math.round(100 * correct / rows.length)}%`;
  document.getElementById('catboost-trees').textContent = catTrees.length;
  document.getElementById('catboost-rules').textContent = catTrees.map((tree, i) => {
    return `Tree ${i + 1}: ${tree.splitLabel || 'leaf'} (lr=${tree.learningRate.toFixed(2)})`;
  }).join('\n');
  drawCatStructure();
}

function initCatBoost() {
  catData = null;
  catTrees = [];
  trainCatBoost();
  renderDatasetTable('catboost-dataset-table', catData,
    [{ key: 'temperature', label: 'Temp' }, { key: 'bloodPressure', label: 'BP' },
     { key: 'cough', label: 'Cough' }, { key: 'fatigue', label: 'Fatigue' },
     { key: 'headache', label: 'Headache' }, { key: 'age', label: 'Age' }],
    'sick', { _header: 'Sick', 1: { text: 'YES', positive: true }, 0: { text: 'NO', positive: false } },
    'Patient Diagnosis Dataset');
}

function resetCatBoost() {
  catData = null;
  catTrees = [];
  drawCatStructure();
  document.getElementById('catboost-accuracy').textContent = '0%';
  document.getElementById('catboost-trees').textContent = '0';
  document.getElementById('catboost-rules').textContent = 'Press Train to build residual trees.';
}

/* ---- Tree structure drawing (proper multi-level) ---- */
function catNodeDepth(node) {
  if (!node.feature) return 0;
  return 1 + Math.max(catNodeDepth(node.left), catNodeDepth(node.right));
}
function catNodeLeaves(node) {
  if (!node.feature) return 1;
  return catNodeLeaves(node.left) + catNodeLeaves(node.right);
}

function catNodeHeight(node) {
  const maxRows = 6;
  const n = node.samples ? Math.min(node.samples.length, maxRows) : 0;
  const tableH = n > 0 ? (18 + n * 15 + (node.samples.length > maxRows ? 15 : 0) + 4) : 0;
  return 68 + tableH + 6;
}

function catMaxNodeH(node, d, level) {
  if (d === level) return catNodeHeight(node);
  if (!node.feature) return 0;
  return Math.max(catMaxNodeH(node.left, d + 1, level), catMaxNodeH(node.right, d + 1, level));
}

function drawCatStructure() {
  const canvas = document.getElementById('catboost-structure-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!catTrees.length) {
    canvas.height = 360;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'center'; ctx.font = '600 14px system-ui';
    ctx.fillText('CatBoost will display residual trees after training', canvas.width / 2, canvas.height / 2);
    return;
  }

  let totalHeight = 10;
  const treeOffsets = [];
  catTrees.forEach((tree) => {
    treeOffsets.push(totalHeight);
    const depth = catNodeDepth(tree);
    let treeH = 24;
    for (let d = 0; d <= depth; d++) {
      treeH += catMaxNodeH(tree, 0, d) + 30;
    }
    totalHeight += treeH + 20;
  });
  canvas.height = Math.max(360, totalHeight);
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  catTrees.forEach((tree, t) => {
    drawCatBoostTree(ctx, tree, t, treeOffsets[t], canvas.width);
  });
}

function drawCatBoostTree(ctx, root, treeIndex, baseY, canvasWidth) {
  const depth = catNodeDepth(root);
  const leaves = catNodeLeaves(root);
  const nodeW = 160, infoH = 68;
  const usableWidth = canvasWidth - 40;
  const tableW = Math.max(nodeW, 210);
  const accentColor = '#22c55e';
  const catFeatures = [['temperature', 'numeric', 'Temp'], ['age', 'numeric', 'Age'], ['bloodPressure', 'categorical', 'BP'], ['cough', 'categorical', 'Cough']];

  // Calculate level Y offsets
  const levelY = [0];
  for (let d = 0; d <= depth; d++) {
    const maxH = catMaxNodeH(root, 0, d);
    if (d < depth) levelY[d + 1] = levelY[d] + maxH + 30;
  }

  ctx.fillStyle = '#64748b'; ctx.font = '700 11px system-ui'; ctx.textAlign = 'left';
  ctx.fillText(`CatBoost Tree ${treeIndex + 1}  (depth=${depth}, leaves=${leaves}, lr=${root.learningRate.toFixed(2)})`, 20, baseY + 12);
  const treeBaseY = baseY + 24;

  const positions = new Map();
  let leafIdx = 0;
  function assignX(n) {
    if (!n.feature) {
      const x = leaves === 1 ? canvasWidth / 2 : 20 + ((leafIdx + 0.5) / leaves) * usableWidth;
      positions.set(n, x); leafIdx++; return x;
    }
    const lx = assignX(n.left), rx = assignX(n.right);
    positions.set(n, (lx + rx) / 2); return (lx + rx) / 2;
  }
  assignX(root);

  function drawN(n, d) {
    const x = positions.get(n), y = treeBaseY + levelY[d];
    const isLeaf = !n.feature;
    const neg = n.sampleCount - n.positiveCount;
    const nodeFullH = catNodeHeight(n);

    if (n.feature) {
      const lx = positions.get(n.left), rx = positions.get(n.right);
      const childY = treeBaseY + levelY[d + 1];
      ctx.beginPath(); ctx.moveTo(x, y + nodeFullH); ctx.lineTo(lx, childY);
      ctx.moveTo(x, y + nodeFullH); ctx.lineTo(rx, childY);
      ctx.strokeStyle = '#475569'; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.font = '600 9px system-ui'; ctx.textAlign = 'center';
      ctx.fillStyle = '#22c55e'; ctx.fillText('True', (x + lx) / 2, (y + nodeFullH + childY) / 2 - 2);
      ctx.fillStyle = '#ef4444'; ctx.fillText('False', (x + rx) / 2, (y + nodeFullH + childY) / 2 - 2);
    }

    // Info box
    if (isLeaf) {
      const c = n.value >= 0 ? '#22c55e' : '#ef4444';
      ctx.fillStyle = c + '33'; ctx.strokeStyle = c;
    } else {
      ctx.fillStyle = '#1e293b'; ctx.strokeStyle = accentColor;
    }
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.roundRect(x - nodeW / 2, y, nodeW, infoH, 7); ctx.fill(); ctx.stroke();
    ctx.textAlign = 'center';

    // Sample IDs
    const idStr = n.sampleIds ? formatSampleIds(n.sampleIds, 5) : `n=${n.sampleCount}`;
    ctx.fillStyle = '#cbd5e1'; ctx.font = '8px ui-monospace, monospace';
    ctx.fillText(idStr, x, y + 12);
    // Class distribution
    ctx.fillStyle = '#facc15'; ctx.font = '600 9px system-ui';
    ctx.fillText(`[${n.positiveCount}+, ${neg}\u2212]`, x, y + 24);

    if (isLeaf) {
      const c = n.value >= 0 ? '#22c55e' : '#ef4444';
      ctx.fillStyle = c; ctx.font = '700 10px system-ui';
      ctx.fillText(`out: ${n.value >= 0 ? '+' : ''}${n.value.toFixed(3)}`, x, y + 40);
      ctx.fillStyle = '#94a3b8'; ctx.font = '8px ui-monospace, monospace';
      ctx.fillText(`predict: ${n.value >= 0 ? 'SICK' : 'HEALTHY'}`, x, y + 54);
    } else {
      ctx.fillStyle = '#f8fafc'; ctx.font = '700 10px system-ui';
      ctx.fillText(n.splitLabel, x, y + 40);
      ctx.fillStyle = '#94a3b8'; ctx.font = '8px ui-monospace, monospace';
      ctx.fillText(`value: ${n.value >= 0 ? '+' : ''}${n.value.toFixed(3)}`, x, y + 54);
    }

    // Mini data table
    if (n.samples && n.samples.length > 0) {
      drawMiniTable(ctx, n, x, y + infoH + 4, tableW, catFeatures, 'Sick', { 0: 'NO', 1: 'YES' }, 6);
    }

    if (n.feature) { drawN(n.left, d + 1); drawN(n.right, d + 1); }
  }
  drawN(root, 0);
}
