const COLORS = ['#38bdf8', '#f43f5e', '#22c55e', '#f59e0b', '#a855f7', '#ec4899', '#14b8a6', '#eab308'];
const CLASS_COLORS = ['#38bdf8', '#fb7185'];

function randNormal(mean = 0, std = 1) {
  let u = 1 - Math.random();
  let v = Math.random();
  return mean + std * Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function sigmoid(value) {
  if (value >= 0) {
    const exp = Math.exp(-value);
    return 1 / (1 + exp);
  }
  const exp = Math.exp(value);
  return exp / (1 + exp);
}

/* ==========================================
   SYNTHETIC DATASET GENERATORS
   Each algorithm gets its own purpose-built dataset.
   ========================================== */

/**
 * Linear Regression: Synthetic salary dataset
 * Features: years_experience (continuous), education_level (1-4), certifications (0-5)
 * Target: salary (continuous)
 * ~80 records with realistic noise
 */
function generateSalaryData() {
  const data = [];
  for (let i = 0; i < 80; i++) {
    const yearsExp = 0.5 + Math.random() * 19.5; // 0.5-20 years
    const education = Math.floor(1 + Math.random() * 4); // 1-4
    const certs = Math.floor(Math.random() * 6); // 0-5
    const salary = 28000 + yearsExp * 3200 + education * 8500 + certs * 2100 + randNormal(0, 4500);
    data.push({ yearsExp, education, certs, salary: Math.max(25000, salary) });
  }
  return data;
}

/**
 * Logistic Regression: Synthetic customer churn dataset
 * Features: monthly_charges, tenure_months, support_tickets, contract_type (0/1)
 * Label: churned (0/1)
 * 120 records, linearly separable with some overlap
 */
function generateChurnData() {
  const data = [];
  for (let i = 0; i < 120; i++) {
    const monthlyCharges = 20 + Math.random() * 80; // 20-100
    const tenure = Math.floor(1 + Math.random() * 72); // 1-72 months
    const tickets = Math.floor(Math.random() * 8); // 0-7
    const contract = Math.random() > 0.5 ? 1 : 0; // month-to-month vs annual
    const score = -2.0 + monthlyCharges * 0.04 - tenure * 0.06 + tickets * 0.5 - contract * 1.5 + randNormal(0, 0.8);
    const churned = sigmoid(score) > 0.5 ? 1 : 0;
    data.push({ monthlyCharges, tenure, tickets, contract, churned });
  }
  return data;
}

/**
 * KNN: Synthetic wine quality dataset
 * Features: acidity, sugar, alcohol, pH, sulfites
 * Labels: 0=low, 1=medium, 2=high quality (3-class)
 * 150 records with overlapping clusters
 */
function generateWineData() {
  const data = [];
  const classParams = [
    { acidity: [7.5, 0.8], sugar: [2.5, 0.7], alcohol: [9.5, 0.6], pH: [3.2, 0.12], sulfites: [45, 12] },
    { acidity: [6.8, 0.6], sugar: [5.0, 1.2], alcohol: [11.0, 0.8], pH: [3.35, 0.10], sulfites: [35, 10] },
    { acidity: [5.8, 0.5], sugar: [3.5, 0.9], alcohol: [12.5, 0.7], pH: [3.45, 0.08], sulfites: [28, 8] }
  ];
  for (let c = 0; c < 3; c++) {
    const p = classParams[c];
    for (let i = 0; i < 50; i++) {
      data.push({
        acidity: Math.max(3.5, randNormal(p.acidity[0], p.acidity[1])),
        sugar: Math.max(0.5, randNormal(p.sugar[0], p.sugar[1])),
        alcohol: Math.max(8, Math.min(15, randNormal(p.alcohol[0], p.alcohol[1]))),
        pH: Math.max(2.8, Math.min(4.0, randNormal(p.pH[0], p.pH[1]))),
        sulfites: Math.max(10, Math.min(80, randNormal(p.sulfites[0], p.sulfites[1]))),
        quality: c
      });
    }
  }
  return data;
}

/**
 * SVM: Synthetic credit risk dataset (multi-class)
 * Returns pre-normalized x,y coordinates for the SVM canvas
 * Supports 2–4 classes with separable clusters
 */
function generateCreditDataMulti(numClasses) {
  numClasses = numClasses || 2;
  const data = [];
  const perClass = Math.floor(100 / numClasses);
  // Cluster centers for each class (x=creditScore normalized, y=debtRatio normalized)
  const centers = [
    { x: 0.72, y: 0.25 }, // Low Risk: high credit score, low debt
    { x: 0.28, y: 0.72 }, // High Risk: low credit score, high debt
    { x: 0.70, y: 0.70 }, // Medium Risk: high credit score, high debt
    { x: 0.30, y: 0.28 }  // Very High Risk: low credit score, low debt (overextended)
  ];
  for (let c = 0; c < numClasses; c++) {
    for (let i = 0; i < perClass; i++) {
      const spread = numClasses <= 2 ? 0.14 : 0.10;
      data.push({
        x: Math.max(0.03, Math.min(0.97, randNormal(centers[c].x, spread))),
        y: Math.max(0.03, Math.min(0.97, randNormal(centers[c].y, spread))),
        risk: c
      });
    }
  }
  return data;
}

/**
 * SVM: Synthetic credit risk dataset (legacy binary, still used elsewhere)
 */
function generateCreditData() {
  const data = [];
  for (let i = 0; i < 100; i++) {
    const isHighRisk = i < 50 ? 0 : 1;
    let income, debtRatio, creditScore, monthsEmployed;
    if (isHighRisk === 0) {
      income = randNormal(72000, 18000);
      debtRatio = Math.max(0.02, Math.min(0.95, randNormal(0.25, 0.12)));
      creditScore = Math.max(300, Math.min(850, randNormal(720, 55)));
      monthsEmployed = Math.max(1, randNormal(84, 30));
    } else {
      income = randNormal(42000, 14000);
      debtRatio = Math.max(0.02, Math.min(0.95, randNormal(0.55, 0.15)));
      creditScore = Math.max(300, Math.min(850, randNormal(560, 65)));
      monthsEmployed = Math.max(1, randNormal(28, 18));
    }
    data.push({
      income: Math.max(10000, income),
      debtRatio,
      creditScore: Math.round(creditScore),
      monthsEmployed: Math.round(Math.max(1, monthsEmployed)),
      risk: isHighRisk
    });
  }
  return data;
}

/**
 * Naive Bayes: Synthetic email spam dataset
 * Features: wordCount, linkCount, capsRatio, hasUnsubscribe, exclamationCount
 * Labels: 0=ham, 1=spam (binary)
 * 120 records
 */
function generateSpamData() {
  const data = [];
  for (let i = 0; i < 120; i++) {
    const isSpam = i < 60 ? 0 : 1;
    let wordCount, linkCount, capsRatio, hasUnsubscribe, exclamationCount;
    if (isSpam === 0) {
      wordCount = Math.max(10, Math.round(randNormal(180, 60)));
      linkCount = Math.max(0, Math.round(randNormal(1.5, 1.2)));
      capsRatio = Math.max(0, Math.min(1, randNormal(0.04, 0.025)));
      hasUnsubscribe = Math.random() > 0.85 ? 1 : 0;
      exclamationCount = Math.max(0, Math.round(randNormal(0.8, 0.9)));
    } else {
      wordCount = Math.max(10, Math.round(randNormal(85, 35)));
      linkCount = Math.max(0, Math.round(randNormal(6, 2.5)));
      capsRatio = Math.max(0, Math.min(1, randNormal(0.22, 0.10)));
      hasUnsubscribe = Math.random() > 0.3 ? 1 : 0;
      exclamationCount = Math.max(0, Math.round(randNormal(5, 2.5)));
    }
    data.push({ wordCount, linkCount, capsRatio, hasUnsubscribe, exclamationCount, spam: isSpam });
  }
  return data;
}

/**
 * Decision Tree: Synthetic loan approval dataset
 * Features: income_bracket (Low/Mid/High), employment (Employed/Self-Employed/Unemployed),
 *           credit_history (Good/Fair/Poor), loan_amount (numeric), age (numeric)
 * Target: approved (0/1)
 * 30 records with categorical + numeric mix
 */
function generateLoanData() {
  const incomeBrackets = ['Low', 'Mid', 'High'];
  const employments = ['Employed', 'Self-Employed', 'Unemployed'];
  const creditHistories = ['Good', 'Fair', 'Poor'];
  const data = [];
  for (let i = 0; i < 30; i++) {
    const income = incomeBrackets[Math.floor(Math.random() * 3)];
    const employment = employments[Math.floor(Math.random() * 3)];
    const credit = creditHistories[Math.floor(Math.random() * 3)];
    const loanAmount = Math.round(5000 + Math.random() * 45000);
    const age = Math.round(22 + Math.random() * 40);
    // Approval logic
    let score = 0;
    if (income === 'High') score += 2; else if (income === 'Mid') score += 1;
    if (employment === 'Employed') score += 1.5; else if (employment === 'Self-Employed') score += 0.5; else score -= 1;
    if (credit === 'Good') score += 2; else if (credit === 'Fair') score += 0.5; else score -= 1.5;
    if (loanAmount < 20000) score += 0.5; else if (loanAmount > 35000) score -= 0.5;
    if (age >= 25 && age <= 55) score += 0.3;
    score += randNormal(0, 0.6);
    const approved = score >= 2.5 ? 1 : 0;
    data.push({ income, employment, credit, loanAmount, age, approved });
  }
  return data;
}

/**
 * AdaBoost / CatBoost: Synthetic patient diagnosis dataset
 * Features: temperature (numeric), blood_pressure (Low/Normal/High),
 *           cough (None/Mild/Severe), fatigue (Yes/No), headache (Yes/No), age (numeric)
 * Target: diagnosis (1=sick, 0=healthy) / (1/-1 for AdaBoost)
 * 24 records with categorical + numeric features
 */
function generatePatientData() {
  const bpLevels = ['Low', 'Normal', 'High'];
  const coughLevels = ['None', 'Mild', 'Severe'];
  const data = [];
  for (let i = 0; i < 24; i++) {
    const temp = Math.round((36.0 + Math.random() * 3.5) * 10) / 10; // 36.0-39.5
    const bp = bpLevels[Math.floor(Math.random() * 3)];
    const cough = coughLevels[Math.floor(Math.random() * 3)];
    const fatigue = Math.random() > 0.5 ? 'Yes' : 'No';
    const headache = Math.random() > 0.5 ? 'Yes' : 'No';
    const age = Math.round(20 + Math.random() * 50);
    let score = 0;
    if (temp > 37.8) score += 2;
    if (temp > 38.5) score += 1;
    if (bp === 'High') score += 1; else if (bp === 'Low') score += 0.5;
    if (cough === 'Severe') score += 1.5; else if (cough === 'Mild') score += 0.5;
    if (fatigue === 'Yes') score += 1;
    if (headache === 'Yes') score += 0.5;
    score += randNormal(0, 0.5);
    const sick = score >= 3 ? 1 : 0;
    data.push({ temperature: temp, bloodPressure: bp, cough, fatigue, headache, age, sick });
  }
  return data;
}

/**
 * Random Forest: Synthetic sensor failure dataset
 * Features: vibration, temperature, pressure, humidity, rpms (all numeric)
 * Labels: 0=normal, 1=failure (binary)
 * 160 records with nonlinear decision boundary (good for ensemble methods)
 */
function generateSensorData() {
  const data = [];
  for (let i = 0; i < 160; i++) {
    const vibration = 0.05 + Math.random() * 0.9;
    const temperature = 0.05 + Math.random() * 0.9;
    const pressure = 0.05 + Math.random() * 0.9;
    const humidity = 0.05 + Math.random() * 0.9;
    const rpms = 0.05 + Math.random() * 0.9;
    // Nonlinear failure boundary: XOR-like + interaction terms
    const failScore = (vibration > 0.55 ? 1 : 0) + (temperature > 0.6 ? 1 : 0) +
      (pressure < 0.3 ? 1 : 0) + (vibration * temperature > 0.35 ? 0.5 : 0) +
      (rpms > 0.7 && humidity > 0.6 ? 1 : 0) + randNormal(0, 0.3);
    const failure = failScore >= 2 ? 1 : 0;
    data.push({ vibration, temperature, pressure, humidity, rpms, failure });
  }
  return data;
}

/**
 * Neural Network: Synthetic spiral dataset
 * Features: x, y coordinates forming 2 interleaved spirals
 * Labels: 0 or 1 (binary, nonlinear boundary)
 * 200 records - requires nonlinear decision boundary
 */
function generateSpiralData() {
  const data = [];
  for (let c = 0; c < 2; c++) {
    for (let i = 0; i < 100; i++) {
      const t = (i / 100) * 2 * Math.PI + (c * Math.PI);
      const r = 0.08 + (i / 100) * 0.35;
      const x = 0.5 + r * Math.cos(t) + randNormal(0, 0.025);
      const y = 0.5 + r * Math.sin(t) + randNormal(0, 0.025);
      data.push({
        x: Math.max(0.02, Math.min(0.98, x)),
        y: Math.max(0.02, Math.min(0.98, y)),
        label: c
      });
    }
  }
  return data;
}

/**
 * XGBoost: Synthetic fraud detection dataset
 * Features: transactionAmount (numeric), hourOfDay (numeric),
 *           merchantType (Food/Retail/Online/Travel), isInternational (0/1),
 *           distanceFromHome (numeric), numRecentTransactions (numeric)
 * Target: fraud (0/1)
 * 40 records with numeric + categorical mix
 */
function generateFraudData() {
  const merchants = ['Food', 'Retail', 'Online', 'Travel'];
  const data = [];
  for (let i = 0; i < 40; i++) {
    const amount = Math.round(5 + Math.random() * 995);
    const hour = Math.floor(Math.random() * 24);
    const merchant = merchants[Math.floor(Math.random() * 4)];
    const isInternational = Math.random() > 0.7 ? 1 : 0;
    const distance = Math.round(Math.random() * 500);
    const recentTxns = Math.floor(Math.random() * 15);
    let score = 0;
    if (amount > 500) score += 1.5;
    if (amount > 800) score += 1;
    if (hour >= 1 && hour <= 5) score += 1.5;
    if (merchant === 'Online') score += 0.8;
    if (merchant === 'Travel') score += 0.5;
    if (isInternational) score += 1.2;
    if (distance > 300) score += 1;
    if (recentTxns > 10) score += 0.8;
    score += randNormal(0, 0.7);
    const fraud = score >= 3.5 ? 1 : 0;
    data.push({ amount, hour, merchant, isInternational, distance, recentTxns, fraud });
  }
  return data;
}

/**
 * Render an HTML dataset table into a container element.
 * @param {string} containerId - DOM element id
 * @param {Array} data - Array of row objects
 * @param {Array} columns - [{key, label, format?}] column definitions
 * @param {string} labelKey - Key for the target/label column
 * @param {Object} labelMap - {value: {text, positive}} mapping for label display
 * @param {string} caption - Table caption text
 */
function renderDatasetTable(containerId, data, columns, labelKey, labelMap, caption) {
  const wrap = document.getElementById(containerId);
  if (!wrap) return;
  let html = `<table><caption>${caption} (${data.length} rows)</caption><thead><tr><th>#</th>`;
  columns.forEach(c => { html += `<th>${c.label}</th>`; });
  html += `<th>${labelMap._header || 'Label'}</th></tr></thead><tbody>`;
  data.forEach((row, i) => {
    html += `<tr><td style="color:#64748b;">D${i + 1}</td>`;
    columns.forEach(c => {
      const val = row[c.key];
      const display = c.format ? c.format(val) : (typeof val === 'number' ? (val % 1 === 0 ? val : val.toFixed(2)) : val);
      html += `<td>${display}</td>`;
    });
    const lv = row[labelKey];
    const lm = labelMap[lv] || { text: lv, positive: false };
    html += `<td class="${lm.positive ? 'label-pos' : 'label-neg'}">${lm.text}</td>`;
    html += '</tr>';
  });
  html += '</tbody></table>';
  wrap.innerHTML = html;
}
