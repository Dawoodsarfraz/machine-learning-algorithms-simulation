# machine-learning-algorithms-simulation

Interactive, dependency-free machine-learning demonstrations that run directly in a web browser.

## Run

Open [index.html](./index.html) to use all available algorithms. No build step or external packages are required.

## Simulations

- **K-Means:** explore centroid initialization, distance metrics, Voronoi regions, and inertia.
- **KNN:** predict a tennis result from the 14 records using normalized categorical and numeric features, configurable K, Euclidean/Manhattan distance, live nearest-neighbor votes, and leave-one-out accuracy.
- **AdaBoost:** combine weighted decision stumps into a stronger classifier.
- **CatBoost:** demonstrate gradient residual boosting with categorical feature splits.
- **Linear Regression:** fit a line with gradient descent and add points to the training set.
- **Logistic Regression:** train a linear binary classifier and compare linearly separable data with XOR.
- **Decision Tree:** inspect Gini-based splits, learned rules, depth, and accuracy.
- **SVM:** train a linear soft-margin classifier and inspect the support vectors.
- **Gaussian Naive Bayes:** classify points using per-class feature means and variances.
- **Random Forest:** compare bootstrap-sampled, randomized decision trees using majority vote.
- **Neural Network:** train a small 2-4-1 sigmoid network on XOR with backpropagation.
- **DBSCAN:** adjust neighborhood radius and minimum points to find clusters and noise.
- **PCA:** view the first principal component and the variance captured by each component.
- **Gradient Descent:** compare SGD, momentum, and Adam on interactive loss surfaces.
## Project Structure

- `css/styles.css` — shared application styles.
- `js/app.js` — tab switching and simulator initialization.
- `js/utils.js` — shared color and math helpers.
- `js/algorithms/` — one JavaScript module per algorithm.

