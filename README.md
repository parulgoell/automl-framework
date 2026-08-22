# AutoML Framework

A lightweight, reusable AutoML framework that automates model selection and comparison for binary classification tasks on any tabular dataset.

## Problem
Automate repeated ML tasks — preprocessing, model training, hyperparameter tuning, evaluation — and provide a systematic way to compare candidate models.

## Methodology
- Standard input: any pandas DataFrame `X` (features) + `y` (binary target)
- Automated preprocessing: median imputation + scaling for numeric columns, most-frequent imputation + one-hot encoding for categorical columns (via `ColumnTransformer`)
- Candidate models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM, KNN
- 5-fold stratified cross-validation for consistent, leakage-safe evaluation
- Hyperparameter tuning per model via `RandomizedSearchCV`
- Models ranked by a configurable scoring metric (F1 by default)
- Returns a leaderboard DataFrame + the best fitted pipeline

## Usage
```python
from automl_framework import SimpleAutoML

automl = SimpleAutoML(scoring='f1', cv_folds=5)
automl.fit(X_train, y_train)

print(automl.leaderboard_)          # ranked model comparison
automl.evaluate(X_test, y_test)     # test-set metrics for the best model
```

## Demonstrated on
- sklearn's Breast Cancer dataset (baseline sanity check)
- IBM Employee Attrition dataset (mixed categorical/numeric, proves generalization)

## Key Learning
Automation removes repetitive coding, not judgment. Choosing the right scoring metric, validating that preprocessing suits the data, and interpreting *why* the top model won are still manual, necessary steps — a leaderboard ranks models, but a person still decides what "best" means for the problem at hand.

## Setup
```bash
pip install -r requirements.txt
```
