"""
SimpleAutoML: A lightweight, reusable AutoML framework.

Usage:
    from automl_framework import SimpleAutoML
    automl = SimpleAutoML(scoring='f1', cv_folds=5)
    automl.fit(X_train, y_train)
    print(automl.leaderboard_)
    automl.evaluate(X_test, y_test)
"""
import pandas as pd
import numpy as np
import time
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


class SimpleAutoML:
    def __init__(self, scoring='f1', cv_folds=5, random_state=42, n_iter=8):
        self.scoring = scoring
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.n_iter = n_iter
        self.leaderboard_ = None
        self.best_model_ = None
        self.best_model_name_ = None
        self.preprocessor_ = None

    def _build_preprocessor(self, X):
        numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

        numeric_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore'))
        ])
        return ColumnTransformer([
            ('num', numeric_pipeline, numeric_cols),
            ('cat', categorical_pipeline, categorical_cols)
        ])

    def _candidate_models(self):
        return {
            'LogisticRegression': (
                LogisticRegression(max_iter=1000, class_weight='balanced', random_state=self.random_state),
                {'model__C': [0.01, 0.1, 1, 10]}
            ),
            'DecisionTree': (
                DecisionTreeClassifier(class_weight='balanced', random_state=self.random_state),
                {'model__max_depth': [3, 5, 10, None], 'model__min_samples_split': [2, 5, 10]}
            ),
            'RandomForest': (
                RandomForestClassifier(class_weight='balanced', random_state=self.random_state, n_jobs=-1),
                {'model__n_estimators': [100, 200], 'model__max_depth': [5, 10, None]}
            ),
            'GradientBoosting': (
                GradientBoostingClassifier(random_state=self.random_state),
                {'model__n_estimators': [100, 200], 'model__learning_rate': [0.05, 0.1]}
            ),
            'SVM': (
                SVC(probability=True, class_weight='balanced', random_state=self.random_state),
                {'model__C': [0.1, 1, 10], 'model__kernel': ['rbf', 'linear']}
            ),
            'KNN': (
                KNeighborsClassifier(),
                {'model__n_neighbors': [3, 5, 7, 9]}
            ),
        }

    def _grid_size(self, param_grid):
        size = 1
        for v in param_grid.values():
            size *= len(v)
        return size

    def fit(self, X, y, verbose=True):
        self.preprocessor_ = self._build_preprocessor(X)
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)

        results, fitted_pipelines = [], {}
        for name, (model, param_grid) in self._candidate_models().items():
            pipeline = Pipeline([('preprocess', self.preprocessor_), ('model', model)])
            start = time.time()
            search = RandomizedSearchCV(
                pipeline, param_grid, n_iter=min(self.n_iter, self._grid_size(param_grid)),
                scoring=self.scoring, cv=cv, random_state=self.random_state, n_jobs=-1
            )
            search.fit(X, y)
            elapsed = time.time() - start
            results.append({'model': name, 'best_score': search.best_score_,
                             'best_params': search.best_params_, 'train_time_sec': round(elapsed, 2)})
            fitted_pipelines[name] = search.best_estimator_
            if verbose:
                print(f"{name}: {self.scoring}={search.best_score_:.4f} ({elapsed:.1f}s)")

        self.leaderboard_ = pd.DataFrame(results).sort_values('best_score', ascending=False).reset_index(drop=True)
        self.best_model_name_ = self.leaderboard_.iloc[0]['model']
        self.best_model_ = fitted_pipelines[self.best_model_name_]
        return self

    def evaluate(self, X_test, y_test):
        preds = self.best_model_.predict(X_test)
        probs = self.best_model_.predict_proba(X_test)[:, 1]
        return {
            'accuracy': accuracy_score(y_test, preds),
            'precision': precision_score(y_test, preds),
            'recall': recall_score(y_test, preds),
            'f1': f1_score(y_test, preds),
            'roc_auc': roc_auc_score(y_test, probs)
        }
