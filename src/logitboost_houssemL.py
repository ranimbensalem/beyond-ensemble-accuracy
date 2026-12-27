"""First LogitBoost of Houssem Langar (week 11), kept for the ablation study.

The shared src/models.py now holds the 16 models used by the whole team,
including a LogitBoost with stumps (depth 1) and learning rate 0.5.
This version uses depth-3 trees and no shrinkage. week12/improvements.py
compares the two on D10 and D11.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class LogitBoost(ClassifierMixin, BaseEstimator):
    """LogitBoost, after Friedman, Hastie & Tibshirani (2000), Algorithm 3.

    Binary gradient boosting on the logistic log-odds F(x). At each
    iteration the "working response" z = (y* - p) / (p*(1-p)) is regressed
    on X with weights w = p*(1-p), where p = 1/(1+exp(-2F)) is the current
    predicted probability, and F is updated with F <- F + 0.5 * f(x).

    Only the additions of the paper's Algorithm 3 are kept (no line search,
    no weight trimming): this is the classic "half-step" LogitBoost.

    Parameters
    ----------
    n_estimators : int, number of boosting iterations (trees).
    max_depth : int, depth of each regression tree.
    random_state : int, seed (reproducibility, R9).
    """

    def __init__(self, n_estimators=100, max_depth=3, random_state=42):
        # Every parameter is stored UNCHANGED (scikit-learn convention,
        # required for clone() to work).
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    # numerical floors/ceilings for stability, as recommended in FHT (2000)
    _P_MIN = 1e-5
    _P_MAX = 1 - 1e-5
    _Z_CLIP = 4.0

    def _sigmoid2(self, F):
        """p = 1 / (1 + exp(-2F)), clipped to avoid dividing by ~0."""
        p = 1.0 / (1.0 + np.exp(-2.0 * F))
        return np.clip(p, self._P_MIN, self._P_MAX)

    def _decision(self, X):
        """F(x) = sum over trees of 0.5 * f_m(x)."""
        F = np.zeros(X.shape[0])
        for tree, scale in self.trees_:
            F += scale * tree.predict(X)
        return F

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        # y* in {0, 1}: the positive class (1 = disease, R2).
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("LogitBoost is strictly binary")
        y_star = (y == self.classes_[1]).astype(float)

        F = np.zeros(X.shape[0])          # F = 0, p = 0.5 at the start
        self.trees_ = []
        rng = self.random_state
        for _ in range(self.n_estimators):
            p = self._sigmoid2(F)          # current probability
            w = p * (1.0 - p)              # weight of each observation
            # working response: z = (y* - p) / (p * (1 - p)), clipped
            z = np.clip((y_star - p) / np.maximum(w, 1e-10), -self._Z_CLIP, self._Z_CLIP)
            # guard against exactly-zero weights (very confident points)
            w = np.maximum(w, 1e-10)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=rng)
            tree.fit(X, z, sample_weight=w)
            self.trees_.append((tree, 0.5))   # F <- F + 0.5 * f(x)
            F = F + 0.5 * tree.predict(X)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "trees_")
        X = check_array(X)
        p = self._sigmoid2(self._decision(X))
        # columns follow classes_ = [class0, class1] = [0, 1] here
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        check_is_fitted(self, "trees_")
        X = check_array(X)
        p = self._sigmoid2(self._decision(X))
        idx = (p >= 0.5).astype(int)
        return self.classes_[idx]
