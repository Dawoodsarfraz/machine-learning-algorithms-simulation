# machine-learning-algorithms-simulation

Interactive, dependency-free machine-learning demonstrations that run directly in a web browser. Each algorithm ships with a custom synthetic dataset, canvas-based visualizations, and tunable hyper-parameters.

## Run

Open [index.html](./index.html) to use all 15 algorithms. No build step or external packages are required — works on GitHub Pages out of the box.

## Algorithms

| # | Algorithm | Dataset | Key Features |
|---|-----------|---------|--------------|
| 1 | **K-Means** | — | Centroid initialization, distance metrics, Voronoi regions, inertia plot |
| 2 | **KNN** | Tennis (14 rows) | Configurable K, Euclidean/Manhattan distance, nearest-neighbor votes, leave-one-out accuracy |
| 3 | **AdaBoost** | Patient Diagnosis (24 rows) | Weighted multi-level decision trees, alpha weights, sample weight updates, mini data tables per node |
| 4 | **CatBoost** | Patient Diagnosis (24 rows) | Gradient residual boosting, categorical feature splits, learning rate control, tree structure visualization |
| 5 | **XGBoost** | Fraud Detection (40 rows) | Gradient/hessian splits, L2 regularization (lambda), shrinkage (eta), gain-based tree visualization |
| 6 | **Linear Regression** | Salary (80 rows) | Gradient descent fitting, interactive point addition |
| 7 | **Logistic Regression** | Customer Churn (120 rows) | Sigmoid decision boundary, linearly separable vs XOR comparison |
| 8 | **Decision Tree** | Loan Approval (30 rows) | Gini-based splits, numeric + categorical features, full tree visualization with mini data tables |
| 9 | **SVM** | Credit Risk (100 rows) | 2–4 class support via one-vs-one, multiple decision boundaries, support vector highlighting |
| 10 | **Gaussian Naive Bayes** | Email Spam (120 rows) | Per-class Gaussian distributions, posterior probability regions |
| 11 | **Random Forest** | Sensor Failure (160 rows) | Bootstrap aggregation, random feature selection, up to 6 tree visualizations with mini data tables |
| 12 | **Neural Network** | Spiral (200 rows) | Configurable hidden layers, sigmoid/ReLU, backpropagation, decision boundary animation |
| 13 | **DBSCAN** | — | Adjustable epsilon and min-points, cluster and noise identification |
| 14 | **PCA** | — | Eigenvector arrows (PC1/PC2), projection lines, variance explained bar chart, covariance matrix display |
| 15 | **Gradient Descent** | — | SGD, momentum, and Adam on interactive 2D loss surfaces |

## Tree Algorithm Features

All tree-based algorithms (Decision Tree, Random Forest, AdaBoost, CatBoost, XGBoost) share a consistent view:

- **Dataset table** — scrollable HTML table showing all training rows with color-coded labels
- **Tree structure canvas** — hierarchical visualization with:
  - Sample IDs at each node (e.g. `{D1, D3, D7, +5}`)
  - Class distribution (e.g. `[12+, 8−]`)
  - Split conditions and Gini/gain metrics
  - Mini data tables under each node showing actual feature values
  - Column dividers and alternating row colors for readability
- **Rules text** — human-readable summary of each tree's root split and structure

## Project Structure

```
├── index.html              — single-page app with all algorithm views
├── css/styles.css          — shared application styles
├── js/
│   ├── app.js              — tab switching and simulator initialization
│   ├── utils.js            — math helpers, synthetic data generators, shared rendering
│   └── algorithms/         — one JavaScript module per algorithm
│       ├── kmeans.js
│       ├── knn.js
│       ├── adaboost.js
│       ├── catboost.js
│       ├── xgboost.js
│       ├── linear-regression.js
│       ├── logistic-regression.js
│       ├── decision-tree.js    — also contains shared tree utilities (drawMiniTable, formatSampleIds)
│       ├── svm.js
│       ├── naive-bayes.js
│       ├── random-forest.js
│       ├── neural-network.js
│       ├── dbscan.js
│       ├── pca.js
│       └── gradient-descent.js
```

