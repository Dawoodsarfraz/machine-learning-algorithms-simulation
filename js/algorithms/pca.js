/* ================= 10. PCA DIMENSIONALITY REDUCTION SIMULATOR ================= */
const pcaCanvas = document.getElementById('pca-canvas');
const pcaCtx = pcaCanvas.getContext('2d');
let pcaPoints = [];
let pcaMean = { x: 0, y: 0 };
let pcaVector = { x: 1, y: 0 };
let pcaVector2 = { x: 0, y: 1 };
let pcaEigen1 = 0, pcaEigen2 = 0;

function initPCAData() {
  const correlation = Number(document.getElementById('pca-corr').value);
  const independentScale = Math.sqrt(1 - correlation * correlation);
  pcaPoints = Array.from({ length: 100 }, () => {
    const first = randNormal();
    const second = correlation * first + independentScale * randNormal();
    return { x: 0.5 + 0.17 * first, y: 0.5 + 0.17 * second };
  });
  calculatePCA();
}

function calculatePCA() {
  pcaMean = {
    x: pcaPoints.reduce((sum, p) => sum + p.x, 0) / pcaPoints.length,
    y: pcaPoints.reduce((sum, p) => sum + p.y, 0) / pcaPoints.length
  };
  const covarianceXX = pcaPoints.reduce((sum, p) => sum + (p.x - pcaMean.x) ** 2, 0) / pcaPoints.length;
  const covarianceYY = pcaPoints.reduce((sum, p) => sum + (p.y - pcaMean.y) ** 2, 0) / pcaPoints.length;
  const covarianceXY = pcaPoints.reduce((sum, p) => sum + (p.x - pcaMean.x) * (p.y - pcaMean.y), 0) / pcaPoints.length;
  const angle = 0.5 * Math.atan2(2 * covarianceXY, covarianceXX - covarianceYY);
  pcaVector = { x: Math.cos(angle), y: Math.sin(angle) };
  pcaVector2 = { x: -Math.sin(angle), y: Math.cos(angle) };
  const root = Math.hypot((covarianceXX - covarianceYY) / 2, covarianceXY);
  pcaEigen1 = Math.max(0, (covarianceXX + covarianceYY) / 2 + root);
  pcaEigen2 = Math.max(0, (covarianceXX + covarianceYY) / 2 - root);
  const total = pcaEigen1 + pcaEigen2 || 1;
  document.getElementById('pca-variance').textContent = `${Math.round(100 * pcaEigen1 / total)}%`;
  document.getElementById('pca-variance2').textContent = `${Math.round(100 * pcaEigen2 / total)}%`;
  document.getElementById('pca-vector').textContent = `(${pcaVector.x.toFixed(3)}, ${pcaVector.y.toFixed(3)})`;
  drawPCA();
}

function drawPCA() {
  const w = pcaCanvas.width, h = pcaCanvas.height;
  const ctx = pcaCtx;
  ctx.clearRect(0, 0, w, h);

  // Plot area with margin for labels and variance bars
  const plotL = 50, plotT = 30, plotR = w - 140, plotB = h - 50;
  const plotW = plotR - plotL, plotH = plotB - plotT;

  // Grid and axes
  ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1;
  for (let i = 0; i <= 10; i++) {
    const gx = plotL + (i / 10) * plotW;
    const gy = plotT + (i / 10) * plotH;
    ctx.beginPath(); ctx.moveTo(gx, plotT); ctx.lineTo(gx, plotB); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(plotL, gy); ctx.lineTo(plotR, gy); ctx.stroke();
  }
  // Axis border
  ctx.strokeStyle = '#334155'; ctx.lineWidth = 1.5;
  ctx.strokeRect(plotL, plotT, plotW, plotH);

  // Axis labels
  ctx.fillStyle = '#94a3b8'; ctx.font = '600 11px system-ui';
  ctx.textAlign = 'center';
  ctx.fillText('Feature X', plotL + plotW / 2, h - 10);
  ctx.save();
  ctx.translate(14, plotT + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText('Feature Y', 0, 0);
  ctx.restore();

  // Tick labels
  ctx.font = '9px ui-monospace, monospace'; ctx.fillStyle = '#64748b';
  for (let i = 0; i <= 4; i++) {
    const v = (i / 4).toFixed(2);
    ctx.textAlign = 'center';
    ctx.fillText(v, plotL + (i / 4) * plotW, plotB + 16);
    ctx.textAlign = 'right';
    ctx.fillText(v, plotL - 6, plotB - (i / 4) * plotH + 3);
  }

  // Helper: data coords to canvas
  function toCanvas(px, py) {
    return { cx: plotL + px * plotW, cy: plotB - py * plotH };
  }

  // Compute projections
  const projections = pcaPoints.map(p => {
    const ox = p.x - pcaMean.x, oy = p.y - pcaMean.y;
    const score = ox * pcaVector.x + oy * pcaVector.y;
    return {
      px: pcaMean.x + score * pcaVector.x,
      py: pcaMean.y + score * pcaVector.y,
      score, source: p
    };
  });
  const extent = Math.max(...projections.map(p => Math.abs(p.score)), 0.05) * 1.3;

  // Draw projection lines (subtle)
  ctx.globalAlpha = 0.3;
  for (const proj of projections) {
    const s = toCanvas(proj.source.x, proj.source.y);
    const d = toCanvas(proj.px, proj.py);
    ctx.beginPath(); ctx.moveTo(s.cx, s.cy); ctx.lineTo(d.cx, d.cy);
    ctx.strokeStyle = '#64748b'; ctx.lineWidth = 0.8; ctx.stroke();
  }
  ctx.globalAlpha = 1;

  // Draw projected points on the PC1 line
  for (const proj of projections) {
    const d = toCanvas(proj.px, proj.py);
    ctx.beginPath(); ctx.arc(d.cx, d.cy, 3, 0, Math.PI * 2);
    ctx.fillStyle = '#f59e0b'; ctx.fill();
  }

  // Draw original data points
  for (const p of pcaPoints) {
    const c = toCanvas(p.x, p.y);
    ctx.beginPath(); ctx.arc(c.cx, c.cy, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = '#38bdf8'; ctx.fill();
    ctx.strokeStyle = '#090d16'; ctx.lineWidth = 1; ctx.stroke();
  }

  // Draw mean point
  const mc = toCanvas(pcaMean.x, pcaMean.y);
  ctx.beginPath(); ctx.arc(mc.cx, mc.cy, 7, 0, Math.PI * 2);
  ctx.fillStyle = '#f8fafc'; ctx.fill();
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2; ctx.stroke();
  ctx.beginPath(); ctx.arc(mc.cx, mc.cy, 2.5, 0, Math.PI * 2);
  ctx.fillStyle = '#38bdf8'; ctx.fill();

  // Draw PC1 axis line
  const pc1Start = toCanvas(pcaMean.x - extent * pcaVector.x, pcaMean.y - extent * pcaVector.y);
  const pc1End = toCanvas(pcaMean.x + extent * pcaVector.x, pcaMean.y + extent * pcaVector.y);
  ctx.beginPath(); ctx.moveTo(pc1Start.cx, pc1Start.cy); ctx.lineTo(pc1End.cx, pc1End.cy);
  ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 2.5; ctx.setLineDash([]); ctx.stroke();

  // PC1 arrowhead
  const arrowLen = 12, arrowAng = 0.4;
  const pc1Angle = Math.atan2(pc1Start.cy - pc1End.cy, pc1End.cx - pc1Start.cx);
  ctx.beginPath();
  ctx.moveTo(pc1End.cx, pc1End.cy);
  ctx.lineTo(pc1End.cx - arrowLen * Math.cos(pc1Angle - arrowAng), pc1End.cy + arrowLen * Math.sin(pc1Angle - arrowAng));
  ctx.moveTo(pc1End.cx, pc1End.cy);
  ctx.lineTo(pc1End.cx - arrowLen * Math.cos(pc1Angle + arrowAng), pc1End.cy + arrowLen * Math.sin(pc1Angle + arrowAng));
  ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 2.5; ctx.stroke();

  // Draw PC2 axis line (dashed)
  const pc2Ext = extent * 0.6;
  const pc2Start = toCanvas(pcaMean.x - pc2Ext * pcaVector2.x, pcaMean.y - pc2Ext * pcaVector2.y);
  const pc2End = toCanvas(pcaMean.x + pc2Ext * pcaVector2.x, pcaMean.y + pc2Ext * pcaVector2.y);
  ctx.beginPath(); ctx.moveTo(pc2Start.cx, pc2Start.cy); ctx.lineTo(pc2End.cx, pc2End.cy);
  ctx.strokeStyle = '#a855f7'; ctx.lineWidth = 1.5; ctx.setLineDash([6, 4]); ctx.stroke();
  ctx.setLineDash([]);

  // PC labels
  ctx.font = '700 11px system-ui'; ctx.textAlign = 'left';
  ctx.fillStyle = '#f59e0b';
  ctx.fillText('PC1', pc1End.cx + 6, pc1End.cy - 4);
  ctx.fillStyle = '#a855f7';
  ctx.fillText('PC2', pc2End.cx + 6, pc2End.cy - 4);

  // Legend
  ctx.font = '600 10px system-ui'; ctx.textAlign = 'left';
  const legX = plotL + 8, legY = plotT + 14;
  ctx.fillStyle = '#38bdf8'; ctx.beginPath(); ctx.arc(legX, legY, 4, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#e2e8f0'; ctx.fillText('Original Data', legX + 10, legY + 3);
  ctx.fillStyle = '#f59e0b'; ctx.beginPath(); ctx.arc(legX, legY + 16, 3, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#e2e8f0'; ctx.fillText('Projected', legX + 10, legY + 19);
  ctx.fillStyle = '#f8fafc'; ctx.beginPath(); ctx.arc(legX, legY + 32, 4, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(legX, legY + 32, 4, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = '#e2e8f0'; ctx.fillText('Mean', legX + 10, legY + 35);

  // ---- Variance Explained Bar Chart (right side) ----
  const barX = plotR + 20, barW = 40, barMaxH = plotH - 60, barTop = plotT + 30;
  const total = pcaEigen1 + pcaEigen2 || 1;
  const pct1 = pcaEigen1 / total, pct2 = pcaEigen2 / total;

  ctx.fillStyle = '#94a3b8'; ctx.font = '700 11px system-ui'; ctx.textAlign = 'center';
  ctx.fillText('Variance', barX + barW / 2 + 20, plotT + 12);
  ctx.fillText('Explained', barX + barW / 2 + 20, plotT + 24);

  // PC1 bar
  const bar1H = pct1 * barMaxH;
  const bar1X = barX + 5;
  ctx.fillStyle = '#f59e0b33';
  ctx.strokeStyle = '#f59e0b';
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.roundRect(bar1X, barTop + barMaxH - bar1H, barW, bar1H, 4); ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#f59e0b'; ctx.font = '700 12px system-ui'; ctx.textAlign = 'center';
  ctx.fillText(`${Math.round(pct1 * 100)}%`, bar1X + barW / 2, barTop + barMaxH - bar1H - 6);
  ctx.fillStyle = '#e2e8f0'; ctx.font = '600 9px system-ui';
  ctx.fillText('PC1', bar1X + barW / 2, barTop + barMaxH + 14);

  // PC2 bar
  const bar2H = pct2 * barMaxH;
  const bar2X = barX + barW + 15;
  ctx.fillStyle = '#a855f733';
  ctx.strokeStyle = '#a855f7';
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.roundRect(bar2X, barTop + barMaxH - bar2H, barW, bar2H, 4); ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#a855f7'; ctx.font = '700 12px system-ui'; ctx.textAlign = 'center';
  ctx.fillText(`${Math.round(pct2 * 100)}%`, bar2X + barW / 2, barTop + barMaxH - bar2H - 6);
  ctx.fillStyle = '#e2e8f0'; ctx.font = '600 9px system-ui';
  ctx.fillText('PC2', bar2X + barW / 2, barTop + barMaxH + 14);

  // Baseline
  ctx.beginPath();
  ctx.moveTo(barX, barTop + barMaxH);
  ctx.lineTo(barX + barW * 2 + 20, barTop + barMaxH);
  ctx.strokeStyle = '#475569'; ctx.lineWidth = 1; ctx.stroke();

  // Covariance matrix display
  const matY = barTop + barMaxH + 40;
  ctx.fillStyle = '#94a3b8'; ctx.font = '700 10px system-ui'; ctx.textAlign = 'center';
  ctx.fillText('Cov Matrix', barX + barW + 10, matY);
  const covXX = pcaPoints.reduce((s, p) => s + (p.x - pcaMean.x) ** 2, 0) / pcaPoints.length;
  const covYY = pcaPoints.reduce((s, p) => s + (p.y - pcaMean.y) ** 2, 0) / pcaPoints.length;
  const covXY = pcaPoints.reduce((s, p) => s + (p.x - pcaMean.x) * (p.y - pcaMean.y), 0) / pcaPoints.length;
  ctx.font = '9px ui-monospace, monospace'; ctx.fillStyle = '#cbd5e1'; ctx.textAlign = 'left';
  ctx.fillText(`[${covXX.toFixed(4)}  ${covXY.toFixed(4)}]`, barX, matY + 16);
  ctx.fillText(`[${covXY.toFixed(4)}  ${covYY.toFixed(4)}]`, barX, matY + 30);
}
