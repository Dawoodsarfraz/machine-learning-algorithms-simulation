/* ================= XGBOOST SIMULATOR (Fraud Detection Dataset) ================= */
/* Gradient Boosted multi-level Trees with L2 regularization (lambda) + shrinkage (eta) */
let xgbTrees = [];
let xgbData = null;

const XGB_FEATURES = [
  ['amount', 'numeric'], ['hour', 'numeric'], ['distance', 'numeric'], ['recentTxns', 'numeric'],
  ['merchant', 'categorical'], ['isInternational', 'categorical']
];

function xgbRows() {
  if (!xgbData) xgbData = generateFraudData();
  return xgbData.map(row => ({
    amount: row.amount,
    hour: row.hour,
    merchant: row.merchant,
    isInternational: row.isInternational,
    distance: row.distance,
    recentTxns: row.recentTxns,
    y: row.fraud
  }));
}

/* Build XGBoost regularized tree with gradient/hessian splits */
function buildXGBTree(rows, gradients, hessians, indices, depth, maxDepth, lambda) {
  const G = indices.reduce((s, i) => s + gradients[i], 0);
  const H = indices.reduce((s, i) => s + hessians[i], 0);
  const value = -G / (H + lambda);
  const posCount = indices.filter(i => rows[i].y === 1).length;
  const node = { value, sampleCount: indices.length, depth, G, H, sampleIds: indices, samples: indices.map(i => rows[i]), positiveCount: posCount };

  if (depth >= maxDepth || indices.length < 4) return node;

  let bestGain = -Infinity, bestSplit = null;
  const parentScore = (G * G) / (H + lambda);

  for (const [feature, type] of XGB_FEATURES) {
    if (type === 'numeric') {
      const sorted = indices.map(i => ({ i, val: rows[i][feature] })).sort((a, b) => a.val - b.val);
      let leftG = 0, leftH = 0;
      for (let k = 0; k < sorted.length - 1; k++) {
        leftG += gradients[sorted[k].i];
        leftH += hessians[sorted[k].i];
        if (sorted[k].val === sorted[k + 1].val) continue;
        const rightG = G - leftG;
        const rightH = H - leftH;
        const gain = (leftG * leftG) / (leftH + lambda) + (rightG * rightG) / (rightH + lambda) - parentScore;
        if (gain > bestGain) {
          const threshold = (sorted[k].val + sorted[k + 1].val) / 2;
          bestSplit = { feature, type, threshold,
            leftIdx: sorted.slice(0, k + 1).map(s => s.i),
            rightIdx: sorted.slice(k + 1).map(s => s.i) };
          bestGain = gain;
        }
      }
    } else {
      const values = [...new Set(indices.map(i => rows[i][feature]))];
      if (values.length < 2) continue;
      for (let mask = 1; mask < (1 << values.length) - 1; mask++) {
        const leftValues = new Set(values.filter((_, j) => mask & (1 << j)));
        let leftG = 0, leftH = 0;
        const leftIdx = [], rightIdx = [];
        indices.forEach(i => {
          if (leftValues.has(rows[i][feature])) {
            leftG += gradients[i]; leftH += hessians[i]; leftIdx.push(i);
          } else { rightIdx.push(i); }
        });
        if (!leftIdx.length || !rightIdx.length) continue;
        const rightG = G - leftG, rightH = H - leftH;
        const gain = (leftG * leftG) / (leftH + lambda) + (rightG * rightG) / (rightH + lambda) - parentScore;
        if (gain > bestGain) {
          bestSplit = { feature, type, leftValues, leftIdx, rightIdx };
          bestGain = gain;
        }
      }
    }
  }

  if (!bestSplit || bestGain <= 0) return node;
  node.feature = bestSplit.feature;
  node.type = bestSplit.type;
  node.threshold = bestSplit.threshold;
  node.leftValues = bestSplit.leftValues;
  node.gain = bestGain;
  node.splitLabel = bestSplit.type === 'numeric'
    ? `${xgbFeatureLabel(bestSplit.feature)} \u2264 ${bestSplit.threshold.toFixed(1)}`
    : `${xgbFeatureLabel(bestSplit.feature)} \u2208 {${[...bestSplit.leftValues].join(', ')}}`;
  node.left = buildXGBTree(rows, gradients, hessians, bestSplit.leftIdx, depth + 1, maxDepth, lambda);
  node.right = buildXGBTree(rows, gradients, hessians, bestSplit.rightIdx, depth + 1, maxDepth, lambda);
  return node;
}

function xgbTreePredict(node, row) {
  if (!node.feature) return node.value;
  const goLeft = node.type === 'numeric'
    ? row[node.feature] <= node.threshold
    : node.leftValues.has(row[node.feature]);
  return goLeft ? xgbTreePredict(node.left, row) : xgbTreePredict(node.right, row);
}

function trainXGBoost() {
  const rounds = Number(document.getElementById('xgb-round').value);
  const eta = Number(document.getElementById('xgb-lr').value);
  const lambda = Number(document.getElementById('xgb-lambda').value);
  const treeDepth = Number(document.getElementById('xgb-depth').value);
  const rows = xgbRows();
  let logits = rows.map(() => 0);
  xgbTrees = [];

  for (let round = 0; round < rounds; round++) {
    const preds = logits.map(l => sigmoid(l));
    const gradients = rows.map((row, i) => preds[i] - row.y);
    const hessians = preds.map(p => p * (1 - p));
    const indices = rows.map((_, i) => i);

    const tree = buildXGBTree(rows, gradients, hessians, indices, 0, treeDepth, lambda);
    if (!tree.feature && xgbTrees.length > 0) break;
    tree.eta = eta;
    xgbTrees.push(tree);

    rows.forEach((row, i) => {
      logits[i] += eta * xgbTreePredict(tree, row);
    });
  }
  updateXGBMetrics();
}

function xgbProbability(row) {
  let logit = 0;
  for (const tree of xgbTrees) logit += tree.eta * xgbTreePredict(tree, row);
  return sigmoid(logit);
}

function updateXGBMetrics() {
  const rows = xgbRows();
  const correct = rows.filter(row => Number(xgbProbability(row) >= 0.5) === row.y).length;
  document.getElementById('xgb-accuracy').textContent = `${Math.round(100 * correct / rows.length)}%`;
  document.getElementById('xgb-trees').textContent = xgbTrees.length;
  document.getElementById('xgb-rules').textContent = xgbTrees.map((tree, i) => {
    return `Tree ${i + 1}: ${tree.splitLabel || 'leaf'} (eta=${tree.eta.toFixed(2)})`;
  }).join('\n');
  drawXGBStructure();
}

function initXGBoost() {
  xgbData = null;
  xgbTrees = [];
  trainXGBoost();
  renderDatasetTable('xgb-dataset-table', xgbData,
    [{ key: 'amount', label: 'Amount' }, { key: 'hour', label: 'Hour' },
     { key: 'merchant', label: 'Merchant' }, { key: 'isInternational', label: 'Intl' },
     { key: 'distance', label: 'Distance' }, { key: 'recentTxns', label: 'Recent Txns' }],
    'fraud', { _header: 'Fraud', 1: { text: 'YES', positive: true }, 0: { text: 'NO', positive: false } },
    'Fraud Detection Dataset');
}

function resetXGBoost() {
  xgbData = null;
  xgbTrees = [];
  drawXGBStructure();
  document.getElementById('xgb-accuracy').textContent = '0%';
  document.getElementById('xgb-trees').textContent = '0';
  document.getElementById('xgb-rules').textContent = 'Press Train to build gradient boosted trees.';
}

function xgbFeatureLabel(feature) {
  return { amount: 'Amount', hour: 'Hour', merchant: 'Merchant', isInternational: 'Intl',
    distance: 'Distance', recentTxns: 'Recent Txns' }[feature] || feature;
}

/* ---- Tree depth helpers ---- */
function xgbNodeDepth(node) {
  if (!node.feature) return 0;
  return 1 + Math.max(xgbNodeDepth(node.left), xgbNodeDepth(node.right));
}
function xgbNodeLeaves(node) {
  if (!node.feature) return 1;
  return xgbNodeLeaves(node.left) + xgbNodeLeaves(node.right);
}

function xgbNodeHeight(node) {
  const maxRows = 6;
  const n = node.samples ? Math.min(node.samples.length, maxRows) : 0;
  const tableH = n > 0 ? (18 + n * 15 + (node.samples.length > maxRows ? 15 : 0) + 4) : 0;
  return 68 + tableH + 6;
}

function xgbMaxNodeH(node, d, level) {
  if (d === level) return xgbNodeHeight(node);
  if (!node.feature) return 0;
  return Math.max(xgbMaxNodeH(node.left, d + 1, level), xgbMaxNodeH(node.right, d + 1, level));
}

function drawXGBStructure() {
  const canvas = document.getElementById('xgb-structure-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!xgbTrees.length) {
    canvas.height = 360;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'center'; ctx.font = '600 14px system-ui';
    ctx.fillText('XGBoost will display gradient boosted trees after training', canvas.width / 2, canvas.height / 2);
    return;
  }

  let totalHeight = 10;
  const treeOffsets = [];
  xgbTrees.forEach((tree) => {
    treeOffsets.push(totalHeight);
    const depth = xgbNodeDepth(tree);
    let treeH = 24;
    for (let d = 0; d <= depth; d++) {
      treeH += xgbMaxNodeH(tree, 0, d) + 30;
    }
    totalHeight += treeH + 20;
  });
  canvas.height = Math.max(360, totalHeight);
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  xgbTrees.forEach((tree, t) => {
    drawXGBTreeVis(ctx, tree, t, treeOffsets[t], canvas.width);
  });
}

function drawXGBTreeVis(ctx, root, treeIndex, baseY, canvasWidth) {
  const depth = xgbNodeDepth(root);
  const leaves = xgbNodeLeaves(root);
  const nodeW = 160, infoH = 68;
  const usableWidth = canvasWidth - 40;
  const tableW = Math.max(nodeW, 210);
  const accentColor = '#f59e0b';
  const xgbFeatures = [['amount', 'numeric', 'Amt'], ['hour', 'numeric', 'Hr'], ['distance', 'numeric', 'Dist'], ['merchant', 'categorical', 'Merch']];

  // Calculate level Y offsets
  const levelY = [0];
  for (let d = 0; d <= depth; d++) {
    const maxH = xgbMaxNodeH(root, 0, d);
    if (d < depth) levelY[d + 1] = levelY[d] + maxH + 30;
  }

  ctx.fillStyle = '#64748b'; ctx.font = '700 11px system-ui'; ctx.textAlign = 'left';
  ctx.fillText(`XGBoost Tree ${treeIndex + 1}  (depth=${depth}, leaves=${leaves}, eta=${root.eta.toFixed(2)})`, 20, baseY + 12);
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
    const nodeFullH = xgbNodeHeight(n);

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
      ctx.fillText(`predict: ${n.value >= 0 ? 'FRAUD' : 'LEGIT'}`, x, y + 54);
    } else {
      ctx.fillStyle = '#f8fafc'; ctx.font = '700 10px system-ui';
      ctx.fillText(n.splitLabel, x, y + 40);
      ctx.fillStyle = '#94a3b8'; ctx.font = '8px ui-monospace, monospace';
      ctx.fillText(`gain: ${(n.gain || 0).toFixed(2)}  val: ${n.value >= 0 ? '+' : ''}${n.value.toFixed(3)}`, x, y + 54);
    }

    // Mini data table
    if (n.samples && n.samples.length > 0) {
      drawMiniTable(ctx, n, x, y + infoH + 4, tableW, xgbFeatures, 'Fraud', { 0: 'NO', 1: 'YES' }, 6);
    }

    if (n.feature) { drawN(n.left, d + 1); drawN(n.right, d + 1); }
  }
  drawN(root, 0);
}
