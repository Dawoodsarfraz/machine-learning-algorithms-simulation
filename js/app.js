/* ================= TAB SWITCHING ================= */
function switchMode(mode, btn) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  stopKMeans();
  stopGD();
  stopLinear();
  stopLogistic();
  stopNetwork();
  document.querySelectorAll('.workspace').forEach(view => view.classList.add('hidden'));
  document.getElementById(`${mode}-view`).classList.remove('hidden');
  if (mode === 'gd' && !gdBgImage) renderGDContour();
}

// Initialize all simulator datasets after every algorithm module has loaded.
initKMeansData();
initKNNData();
initAdaBoost();
initCatBoost();
initXGBoost();
initLinearData();
initLogisticData();
initTreeData();
initSVMData();
initBayesData();
initForestData();
initNetworkData();
initDBSCANData();
initPCAData();
renderGDContour();
resetGDPath();
