/* ================= 4. DECISION TREE SIMULATOR ================= */
const treeCanvas = document.getElementById('tree-canvas');
const treeCtx = treeCanvas.getContext('2d');
let treePoints = [];
let decisionTree = null;

function initTreeData() {
  treePoints = TENNIS_DATA.map(row => ({
    outlook: row.outlook,
    temperature: row.temperature,
    humidity: row.humidity,
    wind: row.wind,
    x: (row.temperature - 17.7) / (29.4 - 17.7),
    y: row.humidity === 'Normal' ? 0.28 : 0.72,
    label: row.tennis
  }));
  buildTree();
}

function gini(samples) {
  if (!samples.length) return 0;
  const positive = samples.reduce((sum, p) => sum + p.label, 0) / samples.length;
  return 2 * positive * (1 - positive);
}

function buildDecisionNode(samples, depth, maxDepth, randomFeature = false) {
  const positives = samples.reduce((sum, p) => sum + p.label, 0);
  const prediction = Number(positives >= samples.length / 2);
  const node = {
    prediction,
    depth,
    sampleCount: samples.length,
    positiveCount: positives,
    impurity: gini(samples)
  };
  if (depth >= maxDepth || positives === 0 || positives === samples.length || samples.length < 4) return node;

  let bestGain = -Infinity;
  let bestSplit = null;
  const parentGini = gini(samples);
  const tennisFeatures = [
    ['temperature', 'numeric'],
    ['outlook', 'categorical'],
    ['humidity', 'categorical'],
    ['wind', 'categorical']
  ];
  const twoFeatureList = [['x', 'numeric'], ['y', 'numeric']];
  const availableFeatures = Object.prototype.hasOwnProperty.call(samples[0], 'temperature')
    ? tennisFeatures
    : twoFeatureList;
  const features = randomFeature
    ? [availableFeatures[Math.floor(Math.random() * availableFeatures.length)]]
    : availableFeatures;
  for (const feature of features) {
    const [featureName, featureType] = Array.isArray(feature) ? feature : [feature, feature === 'temperature' ? 'numeric' : 'categorical'];
    if (featureType === 'numeric') {
      const sorted = [...samples].sort((a, b) => a[featureName] - b[featureName]);
      let leftCount = 0;
      let leftPositive = 0;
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
          bestSplit = {
            feature: featureName,
            type: 'numeric',
            threshold: (sorted[i][featureName] + sorted[i + 1][featureName]) / 2
          };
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
        const weightedGini =
          leftGini * left.length / samples.length +
          rightGini * right.length / samples.length;
        const gain = parentGini - weightedGini;
        if (gain > bestGain) {
          bestGain = gain;
          bestSplit = { feature: featureName, type: 'categorical', leftValues };
        }
      }
    }
  }
  if (!bestSplit || bestGain < -1e-10) return node;
  const left = bestSplit.type === 'numeric'
    ? samples.filter(p => p[bestSplit.feature] <= bestSplit.threshold)
    : samples.filter(p => bestSplit.leftValues.has(p[bestSplit.feature]));
  const right = bestSplit.type === 'numeric'
    ? samples.filter(p => p[bestSplit.feature] > bestSplit.threshold)
    : samples.filter(p => !bestSplit.leftValues.has(p[bestSplit.feature]));
  node.feature = bestSplit.feature;
  node.featureType = bestSplit.type;
  node.threshold = bestSplit.threshold;
  node.leftValues = bestSplit.leftValues;
  node.splitLabel = bestSplit.type === 'numeric'
    ? `${featureLabel(bestSplit.feature)} ≤ ${bestSplit.threshold.toFixed(1)}`
    : `${featureLabel(bestSplit.feature)} in {${[...bestSplit.leftValues].join(', ')}}`;
  node.left = buildDecisionNode(left, depth + 1, maxDepth, randomFeature);
  node.right = buildDecisionNode(right, depth + 1, maxDepth, randomFeature);
  return node;
}

function featureLabel(feature) {
  return {
    temperature: 'Temperature',
    outlook: 'Outlook',
    humidity: 'Humidity',
    wind: 'Wind'
  }[feature] || feature;
}

function predictTree(node, point) {
  if (!node.feature) return node.prediction;
  if (node.featureType === 'numeric') {
    return point[node.feature] <= node.threshold
      ? predictTree(node.left, point)
      : predictTree(node.right, point);
  }
  return node.leftValues.has(point[node.feature])
    ? predictTree(node.left, point)
    : predictTree(node.right, point);
}

function treeStats(node) {
  if (!node.feature) return { depth: node.depth, leaves: 1 };
  const left = treeStats(node.left);
  const right = treeStats(node.right);
  return { depth: Math.max(left.depth, right.depth), leaves: left.leaves + right.leaves };
}

function formatTree(node, indent = '') {
  if (!node.feature) return `${indent}Leaf: predict class ${node.prediction} (${node.sampleCount} samples)\n`;
  return `${indent}${node.splitLabel}  [Gini ${node.impurity.toFixed(3)}, n=${node.sampleCount}]\n` +
    formatTree(node.left, `${indent}  `) +
    `${indent}${node.featureType === 'numeric'
      ? `${featureLabel(node.feature)} > ${node.threshold.toFixed(1)}`
      : `${featureLabel(node.feature)} not in {${[...node.leftValues].join(', ')}}`}\n` +
    formatTree(node.right, `${indent}  `);
}

function drawTreeStructure() {
  const canvas = document.getElementById('tree-structure-canvas');
  const ctx = canvas.getContext('2d');
  const { width: w, height: h } = canvas;
  ctx.clearRect(0, 0, w, h);

  if (!decisionTree) return;

  const stats = treeStats(decisionTree);
  const leafPositions = new Map();
  let leafIndex = 0;

  function assignLeafPositions(node) {
    if (!node.feature) {
      const x = stats.leaves === 1
        ? w / 2
        : ((leafIndex + 0.5) / stats.leaves) * w;
      leafPositions.set(node, x);
      leafIndex++;
      return x;
    }
    const leftX = assignLeafPositions(node.left);
    const rightX = assignLeafPositions(node.right);
    const x = (leftX + rightX) / 2;
    leafPositions.set(node, x);
    return x;
  }

  assignLeafPositions(decisionTree);

  const nodeWidth = 132;
  const nodeHeight = 58;
  const top = 16;
  const levelHeight = stats.depth === 0 ? 0 : (h - top - nodeHeight - 12) / stats.depth;

  function drawNode(node) {
    const x = leafPositions.get(node);
    const y = top + node.depth * levelHeight;

    if (node.feature) {
      const leftX = leafPositions.get(node.left);
      const rightX = leafPositions.get(node.right);
      const leftY = top + (node.depth + 1) * levelHeight;
      ctx.beginPath();
      ctx.moveTo(x, y + nodeHeight);
      ctx.lineTo(leftX, leftY);
      ctx.moveTo(x, y + nodeHeight);
      ctx.lineTo(rightX, leftY);
      ctx.strokeStyle = '#64748b';
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.font = '600 11px system-ui';
      ctx.textAlign = 'center';
      ctx.fillStyle = '#94a3b8';
      ctx.fillText(node.featureType === 'numeric' ? '≤ threshold' : 'IN set',
        (x + leftX) / 2, (y + nodeHeight + leftY) / 2 - 3);
      ctx.fillText(node.featureType === 'numeric' ? '> threshold' : 'NOT IN',
        (x + rightX) / 2, (y + nodeHeight + leftY) / 2 - 3);
    }

    ctx.fillStyle = node.feature ? '#1e293b' : (CLASS_COLORS[node.prediction] + 'cc');
    ctx.strokeStyle = node.feature ? '#38bdf8' : CLASS_COLORS[node.prediction];
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(x - nodeWidth / 2, y, nodeWidth, nodeHeight, 8);
    ctx.fill();
    ctx.stroke();

    ctx.textAlign = 'center';
    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 12px system-ui';
    if (node.feature) {
      ctx.fillText(node.featureType === 'numeric'
        ? `${featureLabel(node.feature)} ≤ ${node.threshold.toFixed(1)}`
        : `${featureLabel(node.feature)} in {${[...node.leftValues].join(', ')}}`, x, y + 20);
    } else {
      ctx.fillText(`LEAF · CLASS ${node.prediction}`, x, y + 20);
    }
    ctx.fillStyle = '#94a3b8';
    ctx.font = '11px ui-monospace, monospace';
    ctx.fillText(`n=${node.sampleCount}  gini=${node.impurity.toFixed(2)}`, x, y + 40);

    if (node.feature) {
      drawNode(node.left);
      drawNode(node.right);
    }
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
  drawTree();
}

function drawTree() {
  if (!decisionTree) return;
  const { width: w, height: h } = treeCanvas;
  treeCtx.clearRect(0, 0, w, h);
  const cell = 8;
  for (let px = 0; px < w; px += cell) {
    for (let py = 0; py < h; py += cell) {
      const temperature = 17.7 + (px / w) * (29.4 - 17.7);
      const prediction = predictTree(decisionTree, {
        temperature,
        outlook: 'Overcast',
        humidity: py / h < 0.5 ? 'Normal' : 'High',
        wind: 'Weak'
      });
      treeCtx.fillStyle = `${CLASS_COLORS[prediction]}28`;
      treeCtx.fillRect(px, py, cell, cell);
    }
  }
  for (const p of treePoints) {
    treeCtx.beginPath();
    treeCtx.arc(p.x * w, (1 - p.y) * h, 5, 0, Math.PI * 2);
    treeCtx.fillStyle = CLASS_COLORS[p.label];
    treeCtx.fill();
    treeCtx.strokeStyle = '#090d16';
    treeCtx.lineWidth = 1.2;
    treeCtx.stroke();
  }
}
