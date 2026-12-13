/* ================= DECISION TREE SIMULATOR (Loan Approval Dataset) ================= */
let treePoints = [];
let decisionTree = null;

function initTreeData() {
  const raw = generateLoanData();
  treePoints = raw.map(row => ({
    income: row.income,
    employment: row.employment,
    credit: row.credit,
    loanAmount: row.loanAmount,
    age: row.age,
    label: row.approved
  }));
  renderDatasetTable('tree-dataset-table', raw,
    [{ key: 'income', label: 'Income' }, { key: 'employment', label: 'Employment' },
     { key: 'credit', label: 'Credit' }, { key: 'loanAmount', label: 'Loan Amt' }, { key: 'age', label: 'Age' }],
    'approved', { _header: 'Approved', 1: { text: 'YES', positive: true }, 0: { text: 'NO', positive: false } },
    'Loan Approval Dataset');
  buildTree();
}

function gini(samples) {
  if (!samples.length) return 0;
  const positive = samples.reduce((sum, p) => sum + p.label, 0) / samples.length;
  return 2 * positive * (1 - positive);
}

function buildDecisionNode(samples, depth, maxDepth, randomFeature = false, sampleIndices = null) {
  const positives = samples.reduce((sum, p) => sum + p.label, 0);
  const prediction = Number(positives >= samples.length / 2);
  const ids = sampleIndices || samples.map((_, i) => i);
  const node = { prediction, depth, sampleCount: samples.length, positiveCount: positives, impurity: gini(samples), sampleIds: ids, samples };
  if (depth >= maxDepth || positives === 0 || positives === samples.length || samples.length < 4) return node;

  let bestGain = -Infinity, bestSplit = null;
  const parentGini = gini(samples);

  const loanFeatures = [
    ['loanAmount', 'numeric'], ['age', 'numeric'],
    ['income', 'categorical'], ['employment', 'categorical'], ['credit', 'categorical']
  ];
  const sensorFeatures = [
    ['vibration', 'numeric'], ['temperature', 'numeric'], ['pressure', 'numeric'],
    ['humidity', 'numeric'], ['rpms', 'numeric']
  ];
  const twoFeatureList = [['x', 'numeric'], ['y', 'numeric']];
  let availableFeatures;
  if (Object.prototype.hasOwnProperty.call(samples[0], 'income')) availableFeatures = loanFeatures;
  else if (Object.prototype.hasOwnProperty.call(samples[0], 'vibration')) availableFeatures = sensorFeatures;
  else availableFeatures = twoFeatureList;

  const features = randomFeature
    ? [availableFeatures[Math.floor(Math.random() * availableFeatures.length)]]
    : availableFeatures;

  for (const feature of features) {
    const [featureName, featureType] = Array.isArray(feature) ? feature : [feature, 'categorical'];
    if (featureType === 'numeric') {
      const sorted = [...samples].sort((a, b) => a[featureName] - b[featureName]);
      let leftCount = 0, leftPositive = 0;
      for (let i = 0; i < sorted.length - 1; i++) {
        leftCount++;
        leftPositive += sorted[i].label;
        if (sorted[i][featureName] === sorted[i + 1][featureName]) continue;
        const rightCount = sorted.length - leftCount;
        const rightPositive = positives - leftPositive;
        const weightedGini =
          (2 * leftPositive * (leftCount - leftPositive) / leftCount +
            2 * rightPositive * (rightCount - rightPositive) / rightCount) / samples.length;
        const gain = parentGini - weightedGini;
        if (gain > bestGain) {
          bestGain = gain;
          bestSplit = { feature: featureName, type: 'numeric', threshold: (sorted[i][featureName] + sorted[i + 1][featureName]) / 2 };
        }
      }
    } else {
      const values = [...new Set(samples.map(p => p[featureName]))];
      for (let mask = 1; mask < (1 << values.length) - 1; mask++) {
        const leftValues = new Set(values.filter((_, i) => mask & (1 << i)));
        const left = samples.filter(p => leftValues.has(p[featureName]));
        if (!left.length || left.length === samples.length) continue;
        const right = samples.filter(p => !leftValues.has(p[featureName]));
        const leftPositive = left.reduce((sum, p) => sum + p.label, 0);
        const rightPositive = right.reduce((sum, p) => sum + p.label, 0);
        const leftGini = 2 * leftPositive * (left.length - leftPositive) / (left.length * left.length);
        const rightGini = 2 * rightPositive * (right.length - rightPositive) / (right.length * right.length);
        const weightedGini = leftGini * left.length / samples.length + rightGini * right.length / samples.length;
        const gain = parentGini - weightedGini;
        if (gain > bestGain) {
          bestGain = gain;
          bestSplit = { feature: featureName, type: 'categorical', leftValues };
        }
      }
    }
  }
  if (!bestSplit || bestGain < -1e-10) return node;
  const leftMask = bestSplit.type === 'numeric'
    ? samples.map(p => p[bestSplit.feature] <= bestSplit.threshold)
    : samples.map(p => bestSplit.leftValues.has(p[bestSplit.feature]));
  const left = samples.filter((_, i) => leftMask[i]);
  const right = samples.filter((_, i) => !leftMask[i]);
  const leftIds = ids.filter((_, i) => leftMask[i]);
  const rightIds = ids.filter((_, i) => !leftMask[i]);
  node.feature = bestSplit.feature;
  node.featureType = bestSplit.type;
  node.threshold = bestSplit.threshold;
  node.leftValues = bestSplit.leftValues;
  node.splitLabel = bestSplit.type === 'numeric'
    ? `${featureLabel(bestSplit.feature)} \u2264 ${bestSplit.threshold.toFixed(0)}`
    : `${featureLabel(bestSplit.feature)} in {${[...bestSplit.leftValues].join(', ')}}`;
  node.left = buildDecisionNode(left, depth + 1, maxDepth, randomFeature, leftIds);
  node.right = buildDecisionNode(right, depth + 1, maxDepth, randomFeature, rightIds);
  return node;
}

function featureLabel(feature) {
  return { loanAmount: 'Loan Amt', age: 'Age', income: 'Income', employment: 'Employ', credit: 'Credit',
    vibration: 'Vibration', temperature: 'Temp', pressure: 'Pressure', humidity: 'Humidity', rpms: 'RPMs',
    bloodPressure: 'BP', cough: 'Cough', fatigue: 'Fatigue', headache: 'Headache',
    x: 'X', y: 'Y' }[feature] || feature;
}

function predictTree(node, point) {
  if (!node.feature) return node.prediction;
  if (node.featureType === 'numeric')
    return point[node.feature] <= node.threshold ? predictTree(node.left, point) : predictTree(node.right, point);
  return node.leftValues.has(point[node.feature]) ? predictTree(node.left, point) : predictTree(node.right, point);
}

function treeStats(node) {
  if (!node.feature) return { depth: node.depth, leaves: 1 };
  const l = treeStats(node.left), r = treeStats(node.right);
  return { depth: Math.max(l.depth, r.depth), leaves: l.leaves + r.leaves };
}

function treeDepth(node) {
  if (!node.feature) return 0;
  return 1 + Math.max(treeDepth(node.left), treeDepth(node.right));
}

function formatTree(node, indent = '') {
  if (!node.feature) {
    const neg = node.sampleCount - node.positiveCount;
    return `${indent}\u25ba PREDICT: ${node.prediction === 1 ? 'APPROVED' : 'DENIED'}  [YES: ${node.positiveCount}, NO: ${neg}]\n`;
  }
  const neg = node.sampleCount - node.positiveCount;
  return `${indent}${node.splitLabel}  [Gini ${node.impurity.toFixed(3)}, n=${node.sampleCount}, YES: ${node.positiveCount}, NO: ${neg}]\n` +
    `${indent}  \u251c\u2500 True:\n` + formatTree(node.left, `${indent}  \u2502  `) +
    `${indent}  \u2514\u2500 False:\n` + formatTree(node.right, `${indent}     `);
}

function formatSampleIds(ids, maxShow) {
  const display = ids.slice(0, maxShow).map(i => `D${i + 1}`);
  if (ids.length > maxShow) display.push(`+${ids.length - maxShow}`);
  return `{${display.join(', ')}}`;
}

/* Draw a mini data table below a tree node on canvas */
function drawMiniTable(ctx, node, x, y, tableW, features, labelName, labelValues, maxRows) {
  maxRows = maxRows || 8;
  const samples = node.samples || [];
  const ids = node.sampleIds || [];
  const shown = Math.min(samples.length, maxRows);
  const rowH = 15, headerH = 18;
  const tableH = headerH + shown * rowH + (samples.length > maxRows ? 15 : 0) + 4;

  // Column setup: ID + features + label
  const cols = ['ID', ...features.map(f => f[2] || featureLabel(f[0])), labelName];
  // Minimum 36px per column, expand table if needed
  const minColW = 38;
  const computedW = Math.max(tableW, cols.length * minColW);
  const colW = computedW / cols.length;
  const tableX = x - computedW / 2;

  // Table background
  ctx.fillStyle = '#0f172a'; ctx.strokeStyle = '#475569'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.roundRect(tableX, y, computedW, tableH, 5); ctx.fill(); ctx.stroke();

  // Header row background
  ctx.fillStyle = '#1e293b';
  ctx.beginPath(); ctx.roundRect(tableX + 1, y + 1, computedW - 2, headerH, [4, 4, 0, 0]); ctx.fill();
  ctx.font = '600 8px ui-monospace, monospace'; ctx.textAlign = 'center';
  ctx.fillStyle = '#94a3b8';
  cols.forEach((col, ci) => {
    ctx.fillText(col, tableX + ci * colW + colW / 2, y + 12);
  });

  // Header bottom border
  ctx.beginPath();
  ctx.moveTo(tableX + 1, y + headerH);
  ctx.lineTo(tableX + computedW - 1, y + headerH);
  ctx.strokeStyle = '#475569'; ctx.lineWidth = 0.5; ctx.stroke();

  // Column dividers
  ctx.strokeStyle = '#334155'; ctx.lineWidth = 0.5;
  for (let ci = 1; ci < cols.length; ci++) {
    const divX = tableX + ci * colW;
    ctx.beginPath(); ctx.moveTo(divX, y + 1); ctx.lineTo(divX, y + headerH + shown * rowH); ctx.stroke();
  }

  // Data rows
  ctx.font = '8px ui-monospace, monospace';
  for (let r = 0; r < shown; r++) {
    const s = samples[r];
    const rowY = y + headerH + r * rowH;
    // Alternating row color
    if (r % 2 === 0) { ctx.fillStyle = '#1e293b55'; ctx.fillRect(tableX + 1, rowY, computedW - 2, rowH); }
    // ID
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'center';
    ctx.fillText(`D${ids[r] + 1}`, tableX + colW / 2, rowY + 11);
    // Feature values
    features.forEach((f, fi) => {
      const val = s[f[0]];
      const display = typeof val === 'number' ? (val % 1 === 0 ? val.toString() : val.toFixed(1)) : val;
      ctx.fillStyle = '#e2e8f0';
      ctx.fillText(display, tableX + (fi + 1) * colW + colW / 2, rowY + 11);
    });
    // Label
    const label = s.label !== undefined ? s.label : (s.y !== undefined ? s.y : '');
    const labelColor = label === 1 ? '#22c55e' : (label === 0 || label === -1) ? '#ef4444' : '#e2e8f0';
    ctx.fillStyle = labelColor; ctx.font = '700 8px ui-monospace, monospace';
    ctx.fillText(labelValues ? (labelValues[label] || label) : label, tableX + (cols.length - 1) * colW + colW / 2, rowY + 11);
    ctx.font = '8px ui-monospace, monospace';
  }
  // Overflow row
  if (samples.length > maxRows) {
    ctx.fillStyle = '#64748b'; ctx.font = '600 8px ui-monospace, monospace'; ctx.textAlign = 'center';
    ctx.fillText(`... +${samples.length - maxRows} more rows`, x, y + headerH + shown * rowH + 11);
  }
  return tableH;
}

function drawTreeStructure() {
  const canvas = document.getElementById('tree-structure-canvas');
  const ctx = canvas.getContext('2d');
  if (!decisionTree) { ctx.clearRect(0, 0, canvas.width, canvas.height); return; }
  const stats = treeStats(decisionTree);
  const depth = treeDepth(decisionTree);
  const nodeWidth = 180, infoH = 70, levelGap = 50, minHGap = 20, topPad = 24, bottomPad = 16;
  // Calculate max table height per level for uniform spacing
  const maxRows = 8;
  const tableRowH = 15, tableHeaderH = 18;
  function maxSamplesAtLevel(node, d, level) {
    if (d === level) return node.sampleCount;
    if (!node.feature) return 0;
    return Math.max(maxSamplesAtLevel(node.left, d + 1, level), maxSamplesAtLevel(node.right, d + 1, level));
  }
  const levelTableH = [];
  for (let d = 0; d <= depth; d++) {
    const maxS = maxSamplesAtLevel(decisionTree, 0, d);
    const shown = Math.min(maxS, maxRows);
    levelTableH[d] = tableHeaderH + shown * tableRowH + (maxS > maxRows ? 15 : 0) + 4;
  }
  const levelHeights = [];
  let totalH = topPad;
  for (let d = 0; d <= depth; d++) {
    levelHeights[d] = totalH;
    totalH += infoH + levelTableH[d] + levelGap;
  }
  totalH += bottomPad;

  const tableW = Math.max(nodeWidth, 220);
  canvas.height = Math.max(360, totalH);
  canvas.width = Math.max(760, stats.leaves * (tableW + minHGap));
  const w = canvas.width;
  ctx.clearRect(0, 0, w, canvas.height);

  const leafPositions = new Map();
  let leafIndex = 0;
  function assignLeafPositions(node) {
    if (!node.feature) {
      const x = stats.leaves === 1 ? w / 2 : ((leafIndex + 0.5) / stats.leaves) * (w - 40) + 20;
      leafPositions.set(node, x); leafIndex++; return x;
    }
    const lx = assignLeafPositions(node.left), rx = assignLeafPositions(node.right);
    const x = (lx + rx) / 2; leafPositions.set(node, x); return x;
  }
  assignLeafPositions(decisionTree);

  // Detect features for table columns
  const loanFeatures = [['income', 'categorical', 'Inc'], ['employment', 'categorical', 'Emp'], ['credit', 'categorical', 'Cred'], ['loanAmount', 'numeric', 'Amt'], ['age', 'numeric', 'Age']];
  const sensorFeatures = [['vibration', 'numeric', 'Vib'], ['temperature', 'numeric', 'Temp'], ['pressure', 'numeric', 'Pres']];
  const sample0 = decisionTree.samples && decisionTree.samples[0];
  const tableFeatures = sample0 && sample0.income !== undefined ? loanFeatures
    : sample0 && sample0.vibration !== undefined ? sensorFeatures
    : [['x', 'numeric', 'X'], ['y', 'numeric', 'Y']];
  const labelName = sample0 && sample0.income !== undefined ? 'Appr' : sample0 && sample0.vibration !== undefined ? 'Fail' : 'Cls';
  const labelValues = sample0 && sample0.income !== undefined ? { 0: 'NO', 1: 'YES' }
    : sample0 && sample0.vibration !== undefined ? { 0: 'OK', 1: 'FAIL' } : { 0: '0', 1: '1' };

  function drawNode(node) {
    const x = leafPositions.get(node);
    const y = levelHeights[node.depth];
    const isLeaf = !node.feature, neg = node.sampleCount - node.positiveCount;
    const nodeBottom = y + infoH + levelTableH[node.depth];

    // Draw edges to children
    if (node.feature) {
      const lx = leafPositions.get(node.left), rx = leafPositions.get(node.right);
      const childY = levelHeights[node.depth + 1];
      ctx.beginPath(); ctx.moveTo(x, nodeBottom); ctx.lineTo(lx, childY); ctx.strokeStyle = '#475569'; ctx.lineWidth = 2; ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x, nodeBottom); ctx.lineTo(rx, childY); ctx.strokeStyle = '#475569'; ctx.lineWidth = 2; ctx.stroke();
      ctx.font = '600 10px system-ui'; ctx.textAlign = 'center';
      ctx.fillStyle = '#22c55e'; ctx.fillText('True', (x + lx) / 2, (nodeBottom + childY) / 2 - 4);
      ctx.fillStyle = '#ef4444'; ctx.fillText('False', (x + rx) / 2, (nodeBottom + childY) / 2 - 4);
    }

    // Info box
    if (isLeaf) { const c = node.prediction === 1 ? '#22c55e' : '#ef4444'; ctx.fillStyle = c + '33'; ctx.strokeStyle = c; }
    else { ctx.fillStyle = '#1e293b'; ctx.strokeStyle = '#38bdf8'; }
    ctx.lineWidth = 2; ctx.beginPath(); ctx.roundRect(x - nodeWidth / 2, y, nodeWidth, infoH, 10); ctx.fill(); ctx.stroke();
    ctx.textAlign = 'center';

    // Sample IDs
    const idStr = node.sampleIds ? formatSampleIds(node.sampleIds, 6) : `n=${node.sampleCount}`;
    ctx.fillStyle = '#cbd5e1'; ctx.font = '9px ui-monospace, monospace';
    ctx.fillText(idStr, x, y + 13);
    // Class distribution
    ctx.fillStyle = '#facc15'; ctx.font = '600 10px system-ui';
    ctx.fillText(`[${node.positiveCount}+, ${neg}\u2212]`, x, y + 27);

    if (isLeaf) {
      const c = node.prediction === 1 ? '#22c55e' : '#ef4444';
      ctx.fillStyle = c; ctx.font = '700 12px system-ui';
      ctx.fillText(node.prediction === 1 ? 'APPROVED' : 'DENIED', x, y + 44);
      ctx.fillStyle = '#94a3b8'; ctx.font = '9px ui-monospace, monospace';
      ctx.fillText(`gini=${node.impurity.toFixed(3)}`, x, y + 58);
    } else {
      ctx.fillStyle = '#f8fafc'; ctx.font = '700 11px system-ui';
      const st = node.featureType === 'numeric'
        ? `${featureLabel(node.feature)} \u2264 ${node.threshold.toFixed(0)}`
        : `${featureLabel(node.feature)} \u2208 {${[...node.leftValues].join(', ')}}`;
      ctx.fillText(st, x, y + 44);
      ctx.fillStyle = '#94a3b8'; ctx.font = '9px ui-monospace, monospace';
      ctx.fillText(`gini=${node.impurity.toFixed(3)}`, x, y + 58);
    }

    // Mini data table below the info box
    if (node.samples && node.samples.length > 0) {
      drawMiniTable(ctx, node, x, y + infoH + 4, tableW, tableFeatures, labelName, labelValues);
    }

    if (node.feature) { drawNode(node.left); drawNode(node.right); }
  }
  drawNode(decisionTree);
}

function buildTree() {
  if (!treePoints.length) return;
  const maxDepth = Number(document.getElementById('tree-depth').value);
  decisionTree = buildDecisionNode(treePoints, 0, maxDepth);
  const stats = treeStats(decisionTree);
  const correct = treePoints.filter(p => predictTree(decisionTree, p) === p.label).length;
  document.getElementById('tree-result-depth').textContent = stats.depth;
  document.getElementById('tree-leaves').textContent = stats.leaves;
  document.getElementById('tree-accuracy').textContent = `${Math.round(100 * correct / treePoints.length)}%`;
  document.getElementById('tree-rules').textContent = formatTree(decisionTree);
  drawTreeStructure();
}
