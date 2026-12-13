/* ================= ADABOOST SIMULATOR (Patient Diagnosis Dataset) ================= */
/* Weighted multi-level decision trees, each round refocuses on misclassified samples */
let adaStumps = [];
let adaData = null;

const ADA_FEATURES = [
  ['temperature', 'numeric'], ['age', 'numeric'],
  ['bloodPressure', 'categorical'], ['cough', 'categorical'],
  ['fatigue', 'categorical'], ['headache', 'categorical']
];

function adaRows() {
  if (!adaData) adaData = generatePatientData();
  return adaData.map(row => ({
    temperature: row.temperature,
    bloodPressure: row.bloodPressure,
    cough: row.cough,
    fatigue: row.fatigue,
    headache: row.headache,
    age: row.age,
    y: row.sick === 1 ? 1 : -1
  }));
}

/* Build weighted decision tree for AdaBoost */
function buildAdaTree(rows, weights, indices, depth, maxDepth) {
  const myWeights = indices.map(i => weights[i]);
  const wSum = myWeights.reduce((a, b) => a + b, 0);
  const wPos = indices.reduce((s, i) => s + (rows[i].y === 1 ? weights[i] : 0), 0);
  const prediction = wPos >= wSum / 2 ? 1 : -1;
  const posCount = indices.filter(i => rows[i].y === 1).length;
  const node = { prediction, sampleCount: indices.length, depth, sampleIds: indices, samples: indices.map(i => rows[i]), positiveCount: posCount };

  if (depth >= maxDepth || indices.length < 4) return node;

  let bestError = Infinity, bestSplit = null;

  for (const [feature, type] of ADA_FEATURES) {
    if (type === 'numeric') {
      const sorted = indices.map(i => ({ i, val: rows[i][feature] })).sort((a, b) => a.val - b.val);
      for (let k = 0; k < sorted.length - 1; k++) {
        if (sorted[k].val === sorted[k + 1].val) continue;
        const threshold = (sorted[k].val + sorted[k + 1].val) / 2;
        const leftIdx = sorted.filter(s => s.val <= threshold).map(s => s.i);
        const rightIdx = sorted.filter(s => s.val > threshold).map(s => s.i);
        if (!leftIdx.length || !rightIdx.length) continue;
        // Choose best prediction for each child
        for (const lp of [-1, 1]) {
          const rp = -lp;
          let error = 0;
          leftIdx.forEach(i => { if (rows[i].y !== lp) error += weights[i]; });
          rightIdx.forEach(i => { if (rows[i].y !== rp) error += weights[i]; });
          if (error < bestError)
            bestSplit = { feature, type, threshold, leftIdx, rightIdx, leftPred: lp, rightPred: rp };
          bestError = Math.min(bestError, error);
        }
      }
    } else {
      const values = [...new Set(indices.map(i => rows[i][feature]))];
      if (values.length < 2) continue;
      for (let mask = 1; mask < (1 << values.length) - 1; mask++) {
        const leftValues = new Set(values.filter((_, j) => mask & (1 << j)));
        const leftIdx = indices.filter(i => leftValues.has(rows[i][feature]));
        const rightIdx = indices.filter(i => !leftValues.has(rows[i][feature]));
        if (!leftIdx.length || !rightIdx.length) continue;
        for (const lp of [-1, 1]) {
          const rp = -lp;
          let error = 0;
          leftIdx.forEach(i => { if (rows[i].y !== lp) error += weights[i]; });
          rightIdx.forEach(i => { if (rows[i].y !== rp) error += weights[i]; });
          if (error < bestError)
            bestSplit = { feature, type, leftValues, leftIdx, rightIdx, leftPred: lp, rightPred: rp };
          bestError = Math.min(bestError, error);
        }
      }
    }
  }

  if (!bestSplit) return node;
  node.feature = bestSplit.feature;
  node.type = bestSplit.type;
  node.threshold = bestSplit.threshold;
  node.leftValues = bestSplit.leftValues;
  node.splitLabel = bestSplit.type === 'numeric'
    ? `${featureLabel(bestSplit.feature)} \u2264 ${bestSplit.threshold.toFixed(1)}`
    : `${featureLabel(bestSplit.feature)} \u2208 {${[...bestSplit.leftValues].join(', ')}}`;
  node.left = buildAdaTree(rows, weights, bestSplit.leftIdx, depth + 1, maxDepth);
  node.right = buildAdaTree(rows, weights, bestSplit.rightIdx, depth + 1, maxDepth);
  return node;
}

function adaTreePredict(node, row) {
  if (!node.feature) return node.prediction;
  const goLeft = node.type === 'numeric'
    ? row[node.feature] <= node.threshold
    : node.leftValues.has(row[node.feature]);
  return goLeft ? adaTreePredict(node.left, row) : adaTreePredict(node.right, row);
}

function trainAdaBoost() {
  const rounds = Number(document.getElementById('adaboost-round').value);
  const treeDepth = Number(document.getElementById('adaboost-depth').value);
  const rows = adaRows();
  let weights = rows.map(() => 1 / rows.length);
  adaStumps = [];

  for (let round = 0; round < rounds; round++) {
    const indices = rows.map((_, i) => i);
    const tree = buildAdaTree(rows, weights, indices, 0, treeDepth);

    // Compute weighted error
    let error = 0;
    rows.forEach((row, i) => {
      if (adaTreePredict(tree, row) !== row.y) error += weights[i];
    });
    error = Math.max(error, 1e-10);
    if (error >= 0.5) break;

    tree.alpha = 0.5 * Math.log((1 - error) / error);
    tree.error = error;
    adaStumps.push(tree);

    let weightSum = 0;
    weights = weights.map((w, i) => {
      const pred = adaTreePredict(tree, rows[i]);
      const nw = w * Math.exp(-tree.alpha * rows[i].y * pred);
      weightSum += nw;
      return nw;
    });
    weights = weights.map(w => w / weightSum);
  }
  updateAdaMetrics();
}

function adaScore(row) {
  return adaStumps.reduce((score, tree) => score + tree.alpha * adaTreePredict(tree, row), 0);
}

function updateAdaMetrics() {
  const rows = adaRows();
  const correct = rows.filter(row => (adaScore(row) >= 0 ? 1 : 0) === (row.y === 1 ? 1 : 0)).length;
  document.getElementById('adaboost-accuracy').textContent = `${Math.round(100 * correct / rows.length)}%`;
  document.getElementById('adaboost-learners').textContent = adaStumps.length;
  document.getElementById('adaboost-rules').textContent = adaStumps.map((tree, i) => {
    return `Tree ${i + 1}: ${tree.splitLabel || 'leaf'} \u00b7 alpha=${tree.alpha.toFixed(3)}`;
  }).join('\n');
  drawAdaStructure();
}

function initAdaBoost() {
  adaData = null;
  adaStumps = [];
  trainAdaBoost();
  renderDatasetTable('adaboost-dataset-table', adaData,
    [{ key: 'temperature', label: 'Temp' }, { key: 'bloodPressure', label: 'BP' },
     { key: 'cough', label: 'Cough' }, { key: 'fatigue', label: 'Fatigue' },
     { key: 'headache', label: 'Headache' }, { key: 'age', label: 'Age' }],
    'sick', { _header: 'Sick', 1: { text: 'YES', positive: true }, 0: { text: 'NO', positive: false } },
    'Patient Diagnosis Dataset');
}

function resetAdaBoost() {
  adaData = null;
  adaStumps = [];
  drawAdaStructure();
  document.getElementById('adaboost-accuracy').textContent = '0%';
  document.getElementById('adaboost-learners').textContent = '0';
  document.getElementById('adaboost-rules').textContent = 'Press Train to build weighted weak learners.';
}

/* ---- Tree depth helpers (reuse catboost naming scheme internally) ---- */
function adaNodeDepth(node) {
  if (!node.feature) return 0;
  return 1 + Math.max(adaNodeDepth(node.left), adaNodeDepth(node.right));
}
function adaNodeLeaves(node) {
  if (!node.feature) return 1;
  return adaNodeLeaves(node.left) + adaNodeLeaves(node.right);
}

function adaNodeHeight(node) {
  const maxRows = 6;
  const n = node.samples ? Math.min(node.samples.length, maxRows) : 0;
  const tableH = n > 0 ? (18 + n * 15 + (node.samples.length > maxRows ? 15 : 0) + 4) : 0;
  return 68 + tableH + 6;
}

function adaMaxNodeH(node, d, level) {
  if (d === level) return adaNodeHeight(node);
  if (!node.feature) return 0;
  return Math.max(adaMaxNodeH(node.left, d + 1, level), adaMaxNodeH(node.right, d + 1, level));
}

function drawAdaStructure() {
  const canvas = document.getElementById('adaboost-structure-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!adaStumps.length) {
    canvas.height = 360;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'center'; ctx.font = '600 14px system-ui';
    ctx.fillText('AdaBoost will display weighted trees after training', canvas.width / 2, canvas.height / 2);
    return;
  }

  let totalHeight = 10;
  const treeOffsets = [];
  adaStumps.forEach((tree, t) => {
    treeOffsets.push(totalHeight);
    const depth = adaNodeDepth(tree);
    let treeH = 24;
    for (let d = 0; d <= depth; d++) {
      treeH += adaMaxNodeH(tree, 0, d) + 30;
    }
    totalHeight += treeH + 20;
  });
  canvas.height = Math.max(360, totalHeight);
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  adaStumps.forEach((tree, t) => {
    drawAdaBoostTree(ctx, tree, t, treeOffsets[t], canvas.width);
  });
}

function drawAdaBoostTree(ctx, root, treeIndex, baseY, canvasWidth) {
  const depth = adaNodeDepth(root);
  const leaves = adaNodeLeaves(root);
  const nodeW = 160, infoH = 68;
  const usableWidth = canvasWidth - 40;
  const tableW = Math.max(nodeW, 210);
  const accentColor = '#38bdf8';
  const adaFeatures = [['temperature', 'numeric', 'Temp'], ['age', 'numeric', 'Age'], ['bloodPressure', 'categorical', 'BP'], ['cough', 'categorical', 'Cough']];

  // Calculate level Y offsets
  const levelY = [0];
  for (let d = 0; d <= depth; d++) {
    const maxH = adaMaxNodeH(root, 0, d);
    if (d < depth) levelY[d + 1] = levelY[d] + maxH + 30;
  }

  ctx.fillStyle = '#64748b'; ctx.font = '700 11px system-ui'; ctx.textAlign = 'left';
  ctx.fillText(`AdaBoost Tree ${treeIndex + 1}  (depth=${depth}, leaves=${leaves}, alpha=${root.alpha.toFixed(3)}, err=${root.error.toFixed(3)})`, 20, baseY + 12);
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
    const nodeFullH = adaNodeHeight(n);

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
      const c = n.prediction === 1 ? '#22c55e' : '#ef4444';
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
      const c = n.prediction === 1 ? '#22c55e' : '#ef4444';
      ctx.fillStyle = c; ctx.font = '700 11px system-ui';
      ctx.fillText(n.prediction === 1 ? 'SICK' : 'HEALTHY', x, y + 40);
      ctx.fillStyle = '#94a3b8'; ctx.font = '8px ui-monospace, monospace';
      ctx.fillText(`class: ${n.prediction === 1 ? '+1' : '-1'}`, x, y + 54);
    } else {
      ctx.fillStyle = '#f8fafc'; ctx.font = '700 10px system-ui';
      ctx.fillText(n.splitLabel, x, y + 40);
      ctx.fillStyle = '#94a3b8'; ctx.font = '8px ui-monospace, monospace';
      ctx.fillText(`predict: ${n.prediction === 1 ? 'SICK' : 'HEALTHY'}`, x, y + 54);
    }

    // Mini data table
    if (n.samples && n.samples.length > 0) {
      drawMiniTable(ctx, n, x, y + infoH + 4, tableW, adaFeatures, 'Sick',
        { 1: '+1', '-1': '-1', [1]: '+1', [-1]: '-1' }, 6);
    }

    if (n.feature) { drawN(n.left, d + 1); drawN(n.right, d + 1); }
  }
  drawN(root, 0);
}
