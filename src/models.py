"""The 15 ensemble models of Mahajan et al. (2024) + our ANN.

This file is SHARED: everybody imports the same models, so the results of
the 8 datasets can be compared. Do not edit it in your dataset folder;
ask for a change instead.

Usage in a notebook:
    from src.models import get_models
    for name, (family, model) in get_models().items():
        ...

Contributor log
---------------
  Houssem Langar   : CatBoost, LogitBoost
  Houssem Chammem  : XGBoost, LightGBM, ANN (MLP)  — branch houssem-chammem
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

# Optional heavy dependencies — degrade gracefully if absent
try:
    from catboost import CatBoostClassifier
    _HAS_CATBOOST = True
except ImportError:
    _HAS_CATBOOST = False

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    _HAS_LGB = True
except ImportError:
    _HAS_LGB = False

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

SEED = 42

# Fixed model names: use exactly these in results.csv so the merge works.
MODEL_NAMES = {
    # Bagging family
    "Classical Bagging": "Bagging",
    "Decision Tree": "Bagging",
    "Dagging": "Bagging",
    "Random Forest": "Bagging",
    "Extra Trees": "Bagging",
    "Random Subspace": "Bagging",
    # Boosting family
    "Classical Boosting": "Boosting",
    "AdaBoost": "Boosting",
    "CatBoost": "Boosting",
    "XGBoost": "Boosting",
    "LightGBM": "Boosting",
    "LogitBoost": "Boosting",
    # Stacking family
    "Classical Stacking": "Stacking",
    "Two-Level Stacking": "Stacking",
    "Multi-Level Stacking": "Stacking",
    # Our extension
    "ANN (MLP)": "ANN",
}


# ── LogitBoost (Houssem Langar) ──────────────────────────────────────────────

class LogitBoost(BaseEstimator, ClassifierMixin):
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
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    _P_MIN = 1e-5
    _P_MAX = 1 - 1e-5
    _Z_CLIP = 4.0

    def _sigmoid2(self, F):
        p = 1.0 / (1.0 + np.exp(-2.0 * F))
        return np.clip(p, self._P_MIN, self._P_MAX)

    def _decision(self, X):
        F = np.zeros(X.shape[0])
        for tree, scale in self.trees_:
            F += scale * tree.predict(X)
        return F

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("LogitBoost is strictly binary")
        y_star = (y == self.classes_[1]).astype(float)
        F = np.zeros(X.shape[0])
        self.trees_ = []
        rng = self.random_state
        for _ in range(self.n_estimators):
            p = self._sigmoid2(F)
            w = p * (1.0 - p)
            z = np.clip(
                (y_star - p) / np.maximum(w, 1e-10),
                -self._Z_CLIP, self._Z_CLIP
            )
            w = np.maximum(w, 1e-10)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=rng)
            tree.fit(X, z, sample_weight=w)
            self.trees_.append((tree, 0.5))
            F = F + 0.5 * tree.predict(X)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "trees_")
        X = check_array(X)
        p = self._sigmoid2(self._decision(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        check_is_fitted(self, "trees_")
        X = check_array(X)
        p = self._sigmoid2(self._decision(X))
        idx = (p >= 0.5).astype(int)
        return self.classes_[idx]


# ── Model factory ────────────────────────────────────────────────────────────

def get_models():
    """Return {model name: (family, unfitted Pipeline or estimator)}.

    Every model is wrapped in Pipeline([imputer, scaler, estimator]) so that
    imputation and scaling are always fitted on the training fold only —
    no data leakage across the CV boundary.

    Models implemented
    ------------------
    Houssem Langar  (branch houssem-langar) : CatBoost, LogitBoost
    Houssem Chammem (branch houssem-chammem): XGBoost, LightGBM, ANN (MLP)
    """
    models: dict[str, tuple[str, Pipeline | None]] = {}

    # Shared pipeline building blocks
    # NOTE: imputer + scaler are cloned fresh for each model, so they are
    # truly independent objects even if the dict is iterated multiple times.
    def _imputer():
        return SimpleImputer(strategy="median")

    def _scaler():
        return StandardScaler()

    def _pipe(estimator):
        return Pipeline([
            ("imputer", _imputer()),
            ("scaler",  _scaler()),
            ("model",   estimator),
        ])

    # ── Houssem Langar: CatBoost ─────────────────────────────────────────────
    models["CatBoost"] = (
        "Boosting",
        _pipe(CatBoostClassifier(iterations=300, verbose=0, random_seed=SEED))
        if _HAS_CATBOOST else None,
    )

    # ── Houssem Langar: LogitBoost ───────────────────────────────────────────
    # LogitBoost operates on the imputed+scaled array, which is fine because
    # it uses regression stumps internally and is scale-invariant in practice,
    # but we wrap it uniformly for consistency with the rest of the pipeline.
    models["LogitBoost"] = (
        "Boosting",
        _pipe(LogitBoost(n_estimators=100, random_state=SEED)),
    )

    # ── Houssem Chammem: XGBoost ─────────────────────────────────────────────
    # 300 trees, max_depth=3, learning_rate=0.1 — mirrors common literature
    # baselines for tabular data.  eval_metric="logloss" suppresses the
    # default warning in newer XGBoost versions.
    models["XGBoost"] = (
        "Boosting",
        _pipe(
            XGBClassifier(
                n_estimators=300,
                max_depth=3,
                learning_rate=0.1,
                eval_metric="logloss",
                random_state=SEED,
                verbosity=0,
            )
        ) if _HAS_XGB else None,
    )

    # ── Houssem Chammem: LightGBM ────────────────────────────────────────────
    # 300 trees, learning_rate=0.05.  verbose=-1 suppresses LightGBM's
    # default INFO messages during each fold fit.
    models["LightGBM"] = (
        "Boosting",
        _pipe(
            LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                random_state=SEED,
                verbose=-1,
            )
        ) if _HAS_LGB else None,
    )

    # ── Houssem Chammem: ANN (MLP) — improved ────────────────────────────────
    # Architecture: 3 hidden layers (128, 64, 32) — deeper capacity to learn
    #   non-linear interactions between glucose, BMI, insulin, age, etc.
    # activation='relu' : faster convergence than tanh on tabular data.
    # solver='adam'     : adaptive moment estimation, robust on small datasets.
    # learning_rate='adaptive' : halves lr when training loss stops improving,
    #   avoids overshooting the minimum on the small 768-row Pima dataset.
    # batch_size=32     : mini-batch gradient descent; reduces variance of
    #   gradient estimates versus full-batch, while remaining fast.
    # alpha=5e-4        : L2 weight-decay; lighter than 1e-3 to let the deeper
    #   network fit but still penalise large weights.
    # early_stopping on 15% validation split with n_iter_no_change=20:
    #   halts training once val-loss plateaus, preventing overfit on small data.
    # max_iter=1000     : budget raised so adaptive lr has room to converge.
    # Scaling is ESSENTIAL for MLPs: StandardScaler in the pipeline ensures
    # the scaler is fitted on training data only — no leakage.
    models["ANN (MLP)"] = (
        "ANN",
        _pipe(
            MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation="relu",
                solver="adam",
                alpha=5e-4,
                batch_size=32,
                learning_rate="adaptive",
                learning_rate_init=1e-3,
                max_iter=1000,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                random_state=SEED,
            )
        ),
    )

    # Drop any model whose dependency was unavailable at import time
    models = {k: v for k, v in models.items() if v[1] is not None}
    return models
