/* ================= 5. GRADIENT DESCENT SIMULATOR ================= */
const gdCanvas = document.getElementById('gd-canvas');
const gdCtx = gdCanvas.getContext('2d');
let gdPos = { x: -1.6, y: 1.4 };
let gdPath = [];
let gdIter = 0;
let gdTimer = null;
let gdBgImage = null;

// Optimizer state variables
let vx = 0, vy = 0, mx = 0, my = 0;

function lossFn(x, y) {
  const type = document.getElementById('gd-surface').value;
  if (type === 'bowl') return 0.3 * x * x + 2.2 * y * y;
  if (type === 'rosenbrock') return 0.05 * (Math.pow(1 - x, 2) + 12 * Math.pow(y - x * x, 2));
  // Saddle + ripples
  return 0.4 * (x * x - y * y) + 0.15 * (x * x * x * x + y * y * y * y) + 0.25 * Math.sin(3 * x) * Math.cos(3 * y);
}

function gradFn(x, y) {
  const eps = 1e-5;
  const dx = (lossFn(x + eps, y) - lossFn(x - eps, y)) / (2 * eps);
  const dy = (lossFn(x, y + eps) - lossFn(x, y - eps)) / (2 * eps);
  return { dx, dy };
}

function toCanvas(x, y) {
  // Domain [-2.2, 2.2] -> canvas pixels
  return {
    px: ((x + 2.2) / 4.4) * gdCanvas.width,
    py: ((2.2 - y) / 4.4) * gdCanvas.height
  };
}

function fromCanvas(px, py) {
  return {
    x: (px / gdCanvas.width) * 4.4 - 2.2,
    y: 2.2 - (py / gdCanvas.height) * 4.4
  };
}

function renderGDContour() {
  const w = gdCanvas.width, h = gdCanvas.height;
  const img = gdCtx.createImageData(w, h);
  for (let py = 0; py < h; py++) {
    for (let px = 0; px < w; px++) {
      const { x, y } = fromCanvas(px, py);
      const l = lossFn(x, y);
      const norm = Math.min(1, Math.log(1 + Math.max(0, l + 0.5)) / 2.2);
      const contour = Math.abs((l * 5) % 1) < 0.08 ? 28 : 0;

      const idx = (py * w + px) * 4;
      img.data[idx]     = Math.min(255, 15 + norm * 210 + contour);
      img.data[idx + 1] = Math.min(255, 25 + (1 - Math.abs(norm - 0.5) * 2) * 140 + contour);
      img.data[idx + 2] = Math.min(255, 65 + (1 - norm) * 185 + contour);
      img.data[idx + 3] = 255;
    }
  }
  gdBgImage = img;
}

function resetGD() {
  stopGD();
  renderGDContour();
  gdPos = { x: -1.65, y: 1.45 };
  resetGDPath();
}

function resetGDPath() {
  stopGD();
  gdIter = 0;
  vx = vy = mx = my = 0;
  gdPath = [{ ...gdPos }];
  updateGDMetrics();
  drawGD();
}

function stepGD() {
  const opt = document.getElementById('gd-opt').value;
  const lr = parseFloat(document.getElementById('gd-lr').value);
  const { dx, dy } = gradFn(gdPos.x, gdPos.y);
  gdIter++;

  if (opt === 'sgd') {
    gdPos.x -= lr * dx;
    gdPos.y -= lr * dy;
  } else if (opt === 'momentum') {
    const beta = 0.9;
    vx = beta * vx + (1 - beta) * dx;
    vy = beta * vy + (1 - beta) * dy;
    gdPos.x -= lr * 2.2 * vx;
    gdPos.y -= lr * 2.2 * vy;
  } else if (opt === 'adam') {
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    mx = b1 * mx + (1 - b1) * dx;
    my = b1 * my + (1 - b1) * dy;
    vx = b2 * vx + (1 - b2) * (dx * dx);
    vy = b2 * vy + (1 - b2) * (dy * dy);
    const mxHat = mx / (1 - Math.pow(b1, gdIter));
    const myHat = my / (1 - Math.pow(b1, gdIter));
    const vxHat = vx / (1 - Math.pow(b2, gdIter));
    const vyHat = vy / (1 - Math.pow(b2, gdIter));
    gdPos.x -= (lr * 1.5) * mxHat / (Math.sqrt(vxHat) + eps);
    gdPos.y -= (lr * 1.5) * myHat / (Math.sqrt(vyHat) + eps);
  }

  gdPos.x = Math.max(-2.2, Math.min(2.2, gdPos.x));
  gdPos.y = Math.max(-2.2, Math.min(2.2, gdPos.y));
  gdPath.push({ ...gdPos });
  updateGDMetrics();
  drawGD();
}

function toggleRunGD() {
  if (gdTimer) { stopGD(); }
  else {
    document.getElementById('gd-run-btn').textContent = 'Pause';
    gdTimer = setInterval(stepGD, 60);
  }
}

function stopGD() {
  clearInterval(gdTimer);
  gdTimer = null;
  document.getElementById('gd-run-btn').textContent = 'Auto Run';
}

function updateGDMetrics() {
  document.getElementById('gd-iter').textContent = gdIter;
  document.getElementById('gd-loss').textContent = lossFn(gdPos.x, gdPos.y).toFixed(4);
  document.getElementById('gd-coords').textContent = `(${gdPos.x.toFixed(3)}, ${gdPos.y.toFixed(3)})`;
}

function drawGD() {
  if (gdBgImage) gdCtx.putImageData(gdBgImage, 0, 0);

  // Draw optimization trajectory
  if (gdPath.length > 1) {
    gdCtx.beginPath();
    gdPath.forEach((pt, i) => {
      const { px, py } = toCanvas(pt.x, pt.y);
      if (i === 0) gdCtx.moveTo(px, py);
      else gdCtx.lineTo(px, py);
    });
    gdCtx.strokeStyle = '#ffffff';
    gdCtx.lineWidth = 2.5;
    gdCtx.stroke();

    // History dots
    gdPath.forEach((pt, i) => {
      if (i % 2 === 0) {
        const { px, py } = toCanvas(pt.x, pt.y);
        gdCtx.beginPath();
        gdCtx.arc(px, py, 3, 0, Math.PI * 2);
        gdCtx.fillStyle = '#38bdf8';
        gdCtx.fill();
      }
    });
  }

  // Current position marker
  const cur = toCanvas(gdPos.x, gdPos.y);
  gdCtx.beginPath();
  gdCtx.arc(cur.px, cur.py, 8, 0, Math.PI * 2);
  gdCtx.fillStyle = '#22c55e';
  gdCtx.fill();
  gdCtx.lineWidth = 2.5;
  gdCtx.strokeStyle = '#ffffff';
  gdCtx.stroke();
}

gdCanvas.addEventListener('click', (e) => {
  const rect = gdCanvas.getBoundingClientRect();
  const px = ((e.clientX - rect.left) / rect.width) * gdCanvas.width;
  const py = ((e.clientY - rect.top) / rect.height) * gdCanvas.height;
  gdPos = fromCanvas(px, py);
  resetGDPath();
});

