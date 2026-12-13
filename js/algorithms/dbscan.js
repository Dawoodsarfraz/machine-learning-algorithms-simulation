/* ================= 9. DBSCAN CLUSTERING SIMULATOR ================= */
const dbCanvas = document.getElementById('db-canvas');
const dbCtx = dbCanvas.getContext('2d');
const DB_COLORS = ['#38bdf8', '#f43f5e', '#22c55e', '#f59e0b', '#a855f7', '#ec4899', '#14b8a6', '#eab308'];
let dbPoints = [];
let dbAssignments = [];

function initDBSCANData() {
  dbPoints = Array.from({ length: 128 }, (_, i) => {
    if (i >= 116) return { x: 0.06 + Math.random() * 0.88, y: 0.06 + Math.random() * 0.88 };
    const center = i % 2 ? 0.3 : 0.7;
    return {
      x: Math.max(0.05, Math.min(0.95, center + randNormal(0, 0.065))),
      y: Math.max(0.05, Math.min(0.95, center + randNormal(0, 0.065)))
    };
  });
  runDBSCAN();
}

function runDBSCAN() {
  if (!dbPoints.length) return;
  const epsilon = Number(document.getElementById('db-eps').value);
  const minPoints = Number(document.getElementById('db-min').value);
  dbAssignments = Array(dbPoints.length).fill(-2);
  let cluster = 0;
  const neighborsOf = index => dbPoints.reduce((neighbors, point, candidate) => {
    if (Math.hypot(point.x - dbPoints[index].x, point.y - dbPoints[index].y) <= epsilon) neighbors.push(candidate);
    return neighbors;
  }, []);

  for (let i = 0; i < dbPoints.length; i++) {
    if (dbAssignments[i] !== -2) continue;
    const neighbors = neighborsOf(i);
    if (neighbors.length < minPoints) {
      dbAssignments[i] = -1;
      continue;
    }
    dbAssignments[i] = cluster;
    const queue = [...neighbors];
    const queued = new Set(queue);
    for (let cursor = 0; cursor < queue.length; cursor++) {
      const candidate = queue[cursor];
      if (dbAssignments[candidate] === -1) dbAssignments[candidate] = cluster;
      if (dbAssignments[candidate] !== -2) continue;
      dbAssignments[candidate] = cluster;
      const candidateNeighbors = neighborsOf(candidate);
      if (candidateNeighbors.length >= minPoints) {
        for (const neighbor of candidateNeighbors) {
          if (!queued.has(neighbor)) {
            queued.add(neighbor);
            queue.push(neighbor);
          }
        }
      }
    }
    cluster++;
  }
  const noise = dbAssignments.filter(label => label === -1).length;
  document.getElementById('db-clusters').textContent = cluster;
  document.getElementById('db-noise').textContent = noise;
  drawDBSCAN();
}

function drawDBSCAN() {
  const { width: w, height: h } = dbCanvas;
  dbCtx.clearRect(0, 0, w, h);
  dbPoints.forEach((p, index) => {
    dbCtx.beginPath();
    dbCtx.arc(p.x * w, (1 - p.y) * h, 5, 0, Math.PI * 2);
    const label = dbAssignments[index];
    dbCtx.fillStyle = label === -1 ? '#94a3b8' : label === -2 ? '#ffffff' : DB_COLORS[label % DB_COLORS.length];
    dbCtx.fill();
    dbCtx.strokeStyle = '#090d16';
    dbCtx.lineWidth = 1.2;
    dbCtx.stroke();
  });
}
