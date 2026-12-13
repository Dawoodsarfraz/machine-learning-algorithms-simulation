/* ================= RANDOM FOREST SIMULATOR (Sensor Failure Dataset) ================= */
let forestPoints = [];
let forestModels = [];

function initForestData() {
  const raw = generateSensorData();
  forestPoints = raw.map(row => ({
    vibration: row.vibration,
    temperature: row.temperature,
    pressure: row.pressure,
    humidity: row.humidity,
    rpms: row.rpms,
    x: row.vibration,
    y: row.temperature,
    label: row.failure
  }));
  renderDatasetTable('forest-dataset-table', raw,
    [{ key: 'vibration', label: 'Vibration', format: v => v.toFixed(2) },
     { key: 'temperature', label: 'Temp', format: v => v.toFixed(2) },
     { key: 'pressure', label: 'Pressure', format: v => v.toFixed(2) },
     { key: 'humidity', label: 'Humidity', format: v => v.toFixed(2) },
     { key: 'rpms', label: 'RPMs', format: v => v.toFixed(2) }],
    'failure', { _header: 'Failure', 1: { text: 'FAIL', positive: true }, 0: { text: 'OK', positive: false } },
    'Sensor Failure Dataset');
  trainForest();
}

function predictForestFull(point) {
  if (!forestModels.length) return 0;
  const votes = forestModels.reduce((sum, tree) => sum + predictTree(tree, point), 0);
  return Number(votes >= forestModels.length / 2);
}

function trainForest() {
  const treeCount = Number(document.getElementById('forest-count').value);
  const depth = Number(document.getElementById('forest-depth').value);
  forestModels = Array.from({ length: treeCount }, () => {
    const bootstrapIdx = Array.from({ length: forestPoints.length }, () =>
      Math.floor(Math.random() * forestPoints.length));
    const bootstrap = bootstrapIdx.map(i => forestPoints[i]);
    return buildDecisionNode(bootstrap, 0, depth, true, bootstrapIdx);
  });
  const correct = forestPoints.filter(p => predictForestFull(p) === p.label).length;
  document.getElementById('forest-accuracy').textContent = `${Math.round(100 * correct / forestPoints.length)}%`;
  document.getElementById('forest-trees').textContent = forestModels.length;
  document.getElementById('forest-rules').textContent = forestModels.map((tree, i) => {
    const d = forestTreeDepth(tree);
    const l = forestTreeLeaves(tree);
    const root = tree.feature
      ? (tree.featureType === 'numeric' ? `${featureLabel(tree.feature)} ≤ ${tree.threshold.toFixed(2)}` : `${featureLabel(tree.feature)} ∈ {...}`)
      : `leaf → ${tree.prediction === 1 ? 'FAILURE' : 'NORMAL'}`;
    return `Tree ${i + 1}: ${root} (depth=${d}, leaves=${l})`;
  }).join('\n');
  drawForestStructure();
}

/* ---------- Forest Tree Structure Visualization ---------- */
function forestTreeDepth(node) {
  if (!node.feature) return 0;
  return 1 + Math.max(forestTreeDepth(node.left), forestTreeDepth(node.right));
}

function forestTreeLeaves(node) {
  if (!node.feature) return 1;
  return forestTreeLeaves(node.left) + forestTreeLeaves(node.right);
}

function forestNodeHeight(node) {
  const maxRows = 6;
  const n = node.samples ? Math.min(node.samples.length, maxRows) : 0;
  const tableH = n > 0 ? (18 + n * 15 + (node.samples.length > maxRows ? 15 : 0) + 4) : 0;
  return 68 + tableH + 6;
}

function forestMaxNodeH(node, d, level) {
  if (d === level) return forestNodeHeight(node);
  if (!node.feature) return 0;
  return Math.max(forestMaxNodeH(node.left, d + 1, level), forestMaxNodeH(node.right, d + 1, level));
}

function drawForestStructure() {
  const canvas = document.getElementById('forest-structure-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!forestModels.length) {
    canvas.height = 360;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'center'; ctx.font = '600 14px system-ui';
    ctx.fillText('Random Forest trees will appear after training', canvas.width / 2, canvas.height / 2);
    return;
  }

  const maxTreesShown = Math.min(forestModels.length, 6);
  // Calculate height per tree dynamically
  let totalHeight = 10;
  const treeOffsets = [];
  for (let t = 0; t < maxTreesShown; t++) {
    treeOffsets.push(totalHeight);
    const tree = forestModels[t];
    const depth = forestTreeDepth(tree);
    let treeH = 24; // header
    for (let d = 0; d <= depth; d++) {
      treeH += forestMaxNodeH(tree, 0, d) + 30;
    }
    totalHeight += treeH + 20;
  }
  if (forestModels.length > maxTreesShown) totalHeight += 20;
  canvas.height = Math.max(360, totalHeight);
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  for (let t = 0; t < maxTreesShown; t++) {
    drawForestMiniTree(ctx, forestModels[t], t, treeOffsets[t], canvas.width);
  }

  if (forestModels.length > maxTreesShown) {
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'center'; ctx.font = '600 12px system-ui';
    ctx.fillText(`... and ${forestModels.length - maxTreesShown} more trees`, canvas.width / 2, totalHeight - 5);
  }
}

function drawForestMiniTree(ctx, node, treeIndex, baseY, canvasWidth) {
  const depth = forestTreeDepth(node);
  const leaves = forestTreeLeaves(node);
  const nodeW = 160, infoH = 68;
  const usableWidth = canvasWidth - 40;
  const tableW = Math.max(nodeW, 200);
  const forestFeatures = [['vibration', 'numeric', 'Vib'], ['temperature', 'numeric', 'Temp'], ['pressure', 'numeric', 'Pres']];

  // Calculate level Y offsets
  const levelY = [0];
  for (let d = 0; d <= depth; d++) {
    const maxH = forestMaxNodeH(node, 0, d);
    if (d < depth) levelY[d + 1] = levelY[d] + maxH + 30;
  }

  // Header
  ctx.fillStyle = '#64748b'; ctx.font = '700 11px system-ui'; ctx.textAlign = 'left';
  ctx.fillText(`Tree ${treeIndex + 1}  (depth=${depth}, leaves=${leaves})`, 20, baseY + 12);
  const treeBaseY = baseY + 24;

  // Assign x positions bottom-up
  const positions = new Map();
  let leafIdx = 0;
  function assignX(n) {
    if (!n.feature) {
      const x = leaves === 1 ? canvasWidth / 2 : 20 + ((leafIdx + 0.5) / leaves) * usableWidth;
      positions.set(n, x); leafIdx++; return x;
    }
    const lx = assignX(n.left), rx = assignX(n.right);
    const x = (lx + rx) / 2;
    positions.set(n, x); return x;
  }
  assignX(node);

  function drawN(n, d) {
    const x = positions.get(n), y = treeBaseY + levelY[d];
    const isLeaf = !n.feature;
    const neg = n.sampleCount - n.positiveCount;
    const nodeFullH = forestNodeHeight(n);

    if (n.feature) {
      const lx = positions.get(n.left), rx = positions.get(n.right);
      const childY = treeBaseY + levelY[d + 1];
      ctx.beginPath(); ctx.moveTo(x, y + nodeFullH); ctx.lineTo(lx, childY);
      ctx.moveTo(x, y + nodeFullH); ctx.lineTo(rx, childY);
      ctx.strokeStyle = '#475569'; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.font = '600 9px system-ui'; ctx.textAlign = 'center';
      ctx.fillStyle = '#22c55e'; ctx.fillText('T', (x + lx) / 2, (y + nodeFullH + childY) / 2 - 2);
      ctx.fillStyle = '#ef4444'; ctx.fillText('F', (x + rx) / 2, (y + nodeFullH + childY) / 2 - 2);
    }

    // Info box
    if (isLeaf) {
      const c = n.prediction === 1 ? '#ef4444' : '#22c55e';
      ctx.fillStyle = c + '33'; ctx.strokeStyle = c;
    } else {
      ctx.fillStyle = '#1e293b'; ctx.strokeStyle = '#38bdf8';
    }
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.roundRect(x - nodeW / 2, y, nodeW, infoH, 6); ctx.fill(); ctx.stroke();
    ctx.textAlign = 'center';

    // Sample IDs
    const idStr = n.sampleIds ? formatSampleIds(n.sampleIds, 5) : `n=${n.sampleCount}`;
    ctx.fillStyle = '#cbd5e1'; ctx.font = '8px ui-monospace, monospace';
    ctx.fillText(idStr, x, y + 12);
    // Class distribution
    ctx.fillStyle = '#facc15'; ctx.font = '600 9px system-ui';
    ctx.fillText(`[${n.positiveCount}+, ${neg}\u2212]`, x, y + 24);

    if (isLeaf) {
      const c = n.prediction === 1 ? '#ef4444' : '#22c55e';
      ctx.fillStyle = c; ctx.font = '700 10px system-ui';
      ctx.fillText(n.prediction === 1 ? 'FAILURE' : 'NORMAL', x, y + 40);
      ctx.fillStyle = '#94a3b8'; ctx.font = '8px ui-monospace, monospace';
      ctx.fillText(`gini=${n.impurity.toFixed(3)}`, x, y + 54);
    } else {
      ctx.fillStyle = '#f8fafc'; ctx.font = '700 10px system-ui';
      const st = n.featureType === 'numeric'
        ? `${featureLabel(n.feature)} \u2264 ${n.threshold.toFixed(2)}`
        : `${featureLabel(n.feature)} \u2208 {...}`;
      ctx.fillText(st, x, y + 40);
      ctx.fillStyle = '#94a3b8'; ctx.font = '8px ui-monospace, monospace';
      ctx.fillText(`gini=${n.impurity.toFixed(3)}`, x, y + 54);
    }

    // Mini data table
    if (n.samples && n.samples.length > 0) {
      drawMiniTable(ctx, n, x, y + infoH + 4, tableW, forestFeatures, 'Fail', { 0: 'OK', 1: 'FAIL' }, 6);
    }

    if (n.feature) { drawN(n.left, d + 1); drawN(n.right, d + 1); }
  }
  drawN(node, 0);
}
