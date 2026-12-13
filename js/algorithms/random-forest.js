/* ================= 7. RANDOM FOREST SIMULATOR ================= */
const forestCanvas = document.getElementById('forest-canvas');
const forestCtx = forestCanvas.getContext('2d');
let forestPoints = [];
let forestModels = [];

function initForestData() {
  forestPoints = Array.from({ length: 140 }, () => {
    const x = 0.06 + Math.random() * 0.88;
    const y = 0.06 + Math.random() * 0.88;
    return { x, y, label: Number((x > 0.5) !== (y > 0.5)) };
  });
  trainForest();
}

function predictForest(x, y) {
  if (!forestModels.length) return 0;
  const votes = forestModels.reduce((sum, tree) => sum + predictTree(tree, { x, y }), 0);
  return Number(votes >= forestModels.length / 2);
}

function trainForest() {
  const treeCount = Number(document.getElementById('forest-count').value);
  const depth = Number(document.getElementById('forest-depth').value);
  forestModels = Array.from({ length: treeCount }, () => {
    const bootstrap = Array.from({ length: forestPoints.length }, () =>
      forestPoints[Math.floor(Math.random() * forestPoints.length)]);
    return buildDecisionNode(bootstrap, 0, depth, true);
  });
  const correct = forestPoints.filter(p => predictForest(p.x, p.y) === p.label).length;
  document.getElementById('forest-accuracy').textContent = `${Math.round(100 * correct / forestPoints.length)}%`;
  document.getElementById('forest-trees').textContent = forestModels.length;
  drawForest();
}

function drawForest() {
  const { width: w, height: h } = forestCanvas;
  for (let px = 0; px < w; px += 8) {
    for (let py = 0; py < h; py += 8) {
      const label = predictForest(px / w, 1 - py / h);
      forestCtx.fillStyle = `${CLASS_COLORS[label]}28`;
      forestCtx.fillRect(px, py, 8, 8);
    }
  }
  for (const p of forestPoints) {
    forestCtx.beginPath();
    forestCtx.arc(p.x * w, (1 - p.y) * h, 4.5, 0, Math.PI * 2);
    forestCtx.fillStyle = CLASS_COLORS[p.label];
    forestCtx.fill();
    forestCtx.strokeStyle = '#090d16';
    forestCtx.lineWidth = 1.2;
    forestCtx.stroke();
  }
}
