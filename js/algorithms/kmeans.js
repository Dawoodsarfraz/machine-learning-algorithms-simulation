/* ================= 1. K-MEANS SIMULATOR ================= */
const kmCanvas = document.getElementById('km-canvas');
const kmCtx = kmCanvas.getContext('2d');

let points = [];
let centroids = [];
let kmIter = 0;
let kmTimer = null;

function initKMeansData() {
  stopKMeans();
  points = [];
  const type = document.getElementById('km-dataset').value;
  const n = 220;

  if (type === 'blobs') {
    const centers = [[0.25, 0.3], [0.75, 0.32], [0.5, 0.75], [0.25, 0.75]];
    for (let i = 0; i < n; i++) {
      const c = centers[i % centers.length];
      points.push({ x: Math.min(0.95, Math.max(0.05, randNormal(c[0], 0.065))), y: Math.min(0.95, Math.max(0.05, randNormal(c[1], 0.065))), cluster: -1 });
    }
  } else if (type === 'moons') {
    for (let i = 0; i < n / 2; i++) {
      const a = (Math.PI * i) / (n / 2);
      points.push({ x: 0.38 + 0.25 * Math.cos(a) + randNormal(0, 0.025), y: 0.55 - 0.25 * Math.sin(a) + randNormal(0, 0.025), cluster: -1 });
      points.push({ x: 0.62 - 0.25 * Math.cos(a) + randNormal(0, 0.025), y: 0.45 + 0.25 * Math.sin(a) + randNormal(0, 0.025), cluster: -1 });
    }
  } else if (type === 'rings') {
    for (let i = 0; i < n; i++) {
      const r = i < n * 0.4 ? randNormal(0.14, 0.02) : randNormal(0.34, 0.025);
      const theta = Math.random() * 2 * Math.PI;
      points.push({ x: 0.5 + r * Math.cos(theta), y: 0.5 + r * Math.sin(theta), cluster: -1 });
    }
  } else {
    for (let i = 0; i < n; i++) {
      points.push({ x: 0.08 + Math.random() * 0.84, y: 0.08 + Math.random() * 0.84, cluster: -1 });
    }
  }
  resetCentroids();
}

function dist(a, b) {
  const metric = document.getElementById('km-metric').value;
  if (metric === 'manhattan') return Math.abs(a.x - b.x) + Math.abs(a.y - b.y);
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function resetCentroids() {
  stopKMeans();
  const k = parseInt(document.getElementById('km-k').value);
  const initMethod = document.getElementById('km-init').value;
  centroids = [];
  kmIter = 0;

  if (initMethod === 'random' || points.length < k) {
    for (let i = 0; i < k; i++) {
      const p = points[Math.floor(Math.random() * points.length)];
      centroids.push({ x: p.x + (Math.random() - 0.5) * 0.02, y: p.y + (Math.random() - 0.5) * 0.02 });
    }
  } else {
    // K-Means++ initialization
    centroids.push({ ...points[Math.floor(Math.random() * points.length)] });
    while (centroids.length < k) {
      const d2 = points.map(p => Math.min(...centroids.map(c => Math.pow(dist(p, c), 2))));
      const sum = d2.reduce((a, b) => a + b, 0);
      if (sum === 0) {
        const p = points[Math.floor(Math.random() * points.length)];
        centroids.push({ x: p.x, y: p.y });
        continue;
      }
      let r = Math.random() * sum;
      for (let i = 0; i < points.length; i++) {
        r -= d2[i];
        if (r <= 0) { centroids.push({ x: points[i].x, y: points[i].y }); break; }
      }
    }
  }
  assignClusters();
  updateKMMetrics('Initialized');
  drawKMeans();
}

function assignClusters() {
  for (const p of points) {
    let best = 0, bestD = Infinity;
    centroids.forEach((c, idx) => {
      const d = dist(p, c);
      if (d < bestD) { bestD = d; best = idx; }
    });
    p.cluster = best;
  }
}

function stepKMeans() {
  assignClusters();
  let maxShift = 0;

  centroids.forEach((c, idx) => {
    const members = points.filter(p => p.cluster === idx);
    if (members.length > 0) {
      const nx = members.reduce((s, p) => s + p.x, 0) / members.length;
      const ny = members.reduce((s, p) => s + p.y, 0) / members.length;
      maxShift = Math.max(maxShift, Math.hypot(nx - c.x, ny - c.y));
      c.x = nx;
      c.y = ny;
    }
  });

  assignClusters();
  kmIter++;

  if (maxShift < 1e-5) {
    stopKMeans();
    updateKMMetrics('Converged!');
  } else {
    updateKMMetrics('Running...');
  }
  drawKMeans();
}

function toggleRunKMeans() {
  if (kmTimer) { stopKMeans(); }
  else {
    document.getElementById('km-run-btn').textContent = 'Pause';
    kmTimer = setInterval(stepKMeans, 450);
  }
}

function stopKMeans() {
  clearInterval(kmTimer);
  kmTimer = null;
  document.getElementById('km-run-btn').textContent = 'Auto Run';
}

function updateKMMetrics(statusText) {
  const inertia = points.reduce((sum, p) => sum + Math.pow(dist(p, centroids[p.cluster]), 2), 0);
  document.getElementById('km-iter').textContent = kmIter;
  document.getElementById('km-inertia').textContent = inertia.toFixed(2);
  const st = document.getElementById('km-status');
  st.textContent = statusText;
  st.style.color = statusText === 'Converged!' ? 'var(--success)' : 'var(--accent)';
}

function drawKMeans() {
  const w = kmCanvas.width, h = kmCanvas.height;
  kmCtx.clearRect(0, 0, w, h);

  // Coarse Voronoi shading
  const cell = 10;
  for (let px = 0; px < w; px += cell) {
    for (let py = 0; py < h; py += cell) {
      const pt = { x: px / w, y: py / h };
      let best = 0, bestD = Infinity;
      centroids.forEach((c, idx) => {
        const d = dist(pt, c);
        if (d < bestD) { bestD = d; best = idx; }
      });
      kmCtx.fillStyle = COLORS[best % COLORS.length] + '18';
      kmCtx.fillRect(px, py, cell, cell);
    }
  }

  // Draw data points
  for (const p of points) {
    kmCtx.beginPath();
    kmCtx.arc(p.x * w, p.y * h, 5, 0, Math.PI * 2);
    kmCtx.fillStyle = p.cluster >= 0 ? COLORS[p.cluster % COLORS.length] : '#fff';
    kmCtx.fill();
    kmCtx.strokeStyle = '#090d16';
    kmCtx.lineWidth = 1.2;
    kmCtx.stroke();
  }

  // Draw centroids
  centroids.forEach((c, idx) => {
    const cx = c.x * w, cy = c.y * h;
    kmCtx.beginPath();
    kmCtx.arc(cx, cy, 11, 0, Math.PI * 2);
    kmCtx.fillStyle = COLORS[idx % COLORS.length];
    kmCtx.fill();
    kmCtx.lineWidth = 3;
    kmCtx.strokeStyle = '#ffffff';
    kmCtx.stroke();

    // Crosshair inside centroid
    kmCtx.beginPath();
    kmCtx.moveTo(cx - 5, cy); kmCtx.lineTo(cx + 5, cy);
    kmCtx.moveTo(cx, cy - 5); kmCtx.lineTo(cx, cy + 5);
    kmCtx.strokeStyle = '#090d16';
    kmCtx.lineWidth = 2;
    kmCtx.stroke();
  });
}

kmCanvas.addEventListener('click', (e) => {
  const rect = kmCanvas.getBoundingClientRect();
  const x = (e.clientX - rect.left) / rect.width;
  const y = (e.clientY - rect.top) / rect.height;
  points.push({ x, y, cluster: -1 });
  assignClusters();
  updateKMMetrics('Point Added');
  drawKMeans();
});
