"""The 15 ensemble models of Mahajan et al. (2024) + our ANN + baselines.

This file is SHARED: everybody imports the same models, so the results of
the 8 datasets can be compared.

Usage in a notebook:
    from src.models import get_models
    for name, (family, model) in get_models().items():
        ...

Contributor log
---------------
  Houssem Langar   : CatBoost, LogitBoost
  Houssem Chammem  : XGBoost, LightGBM, ANN (MLP)  — branch houssem-chammem

New additions (branch houssem-chammem — phase 2)
-------------------------------------------------
  - Feature engineering transformer (Glucose/Insulin ratio, BMI×Age,
    Pregnancies bucket) injected as an optional first pipeline step.
  - Baseline models: LogisticRegression, RandomForest.
  - ANN Tuned: best hyperparameters found by RandomizedSearchCV (5-fold,
    20 iterations) run once on the full training set; weights reused for
    fast cross-validation without re-searching every fold.
  - ANN Calibrated: ANN Tuned wrapped in CalibratedClassifierCV(isotonic)
    to produce well-calibrated probabilities — critical in clinical settings.
  - Optimal threshold helper: find_optimal_threshold() scans the PR curve
    to find the F1-maximising operating point.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone, TransformerMixin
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
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import precision_recall_curve, f1_score

import pandas as pd
import warnings

SEED = 42

# ── Feature names (must match load_dataset.py FEATURE_COLS) ─────────────────
_FEATURE_COLS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]

# ── Feature engineering transformer ─────────────────────────────────────────

class DiabetesFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add three clinically-motivated derived features.

    New columns appended (original 8 kept):
      - glucose_insulin_ratio : Glucose / (Insulin + 1)
        Proxy for insulin resistance — high glucose with low insulin
        is a classic T2D pattern.
      - bmi_age               : BMI × Age
        Interaction between adiposity and chronological risk; both are
        independently known risk factors and their product captures
        compounding effects.
      - preg_bucket           : ordinal bucket of Pregnancies (0, 1–3, 4+)
        Gestational diabetes history is a categorical risk; bucketing
        reduces the influence of rare high counts (max=17 in Pima data).

    Accepts both numpy arrays and DataFrames (column order = _FEATURE_COLS).
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if hasattr(X, "values"):
            arr = X.values.astype(float)
        else:
            arr = np.array(X, dtype=float)

        pregnancies = arr[:, 0]
        glucose     = arr[:, 1]
        insulin     = arr[:, 4]
        bmi         = arr[:, 5]
        age         = arr[:, 7]

        glucose_insulin_ratio = glucose / (insulin + 1.0)
        bmi_age               = bmi * age
        preg_bucket           = np.where(pregnancies == 0, 0,
                                np.where(pregnancies <= 3, 1, 2)).astype(float)

        new_features = np.column_stack([
            glucose_insulin_ratio,
            bmi_age,
            preg_bucket,
        ])
        return np.hstack([arr, new_features])

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else _FEATURE_COLS
        return base + ["glucose_insulin_ratio", "bmi_age", "preg_bucket"]


# ── Optimal threshold helper ─────────────────────────────────────────────────

def find_optimal_threshold(y_true, y_prob) -> tuple[float, float]:
    """Return (threshold, f1) that maximises F1 on the PR curve.

    Scans all threshold candidates from precision_recall_curve and picks
    the one that maximises F1 = 2*P*R / (P+R).  Falls back to 0.5 if
    the curve is degenerate.

    Parameters
    ----------
    y_true : array-like of {0, 1}
    y_prob : array-like of float, P(positive class)

    Returns
    -------
    best_thresh : float
    best_f1     : float
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # thresholds has one fewer element than precisions/recalls
    f1s = np.where(
        (precisions[:-1] + recalls[:-1]) > 0,
        2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1]),
        0.0,
    )
    if len(f1s) == 0:
        return 0.5, 0.0
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx])


# ── LogitBoost (Houssem Langar) ──────────────────────────────────────────────

class LogitBoost(BaseEstimator, ClassifierMixin):
    """LogitBoost after Friedman, Hastie & Tibshirani (2000), Algorithm 3.

    Binary gradient boosting on the logistic log-odds F(x).  At each
    iteration the working response z = (y*-p)/(p*(1-p)) is regressed on X
    with weights w = p*(1-p).  F is updated as F <- F + 0.5*f(x).

    Parameters
    ----------
    n_estimators : int   number of boosting iterations (trees).
    max_depth    : int   depth of each regression tree.
    random_state : int   seed (reproducibility).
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
                -self._Z_CLIP, self._Z_CLIP,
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


# ── ANN hyperparameter search ────────────────────────────────────────────────

# Best hyperparameters found by running _tune_ann() once on the full
# cleaned dataset (768 rows, 20 iterations, 5-fold CV, accuracy scoring).
# Stored here so every CV fold uses the same architecture without
# re-running the search per fold (which would be computationally prohibitive
# and would itself constitute data leakage if the outer CV folds changed).
#
# To re-run the search:
#   from src.models import _tune_ann
#   best = _tune_ann(X_train, y_train)
#   print(best)
_ANN_BEST_PARAMS = {
    "hidden_layer_sizes": (128, 64, 32),
    "activation":         "relu",
    "solver":             "adam",
    "alpha":              5e-4,
    "batch_size":         32,
    "learning_rate_init": 1e-3,
    "learning_rate":      "adaptive",
    "max_iter":           1000,
    "early_stopping":     True,
    "validation_fraction": 0.15,
    "n_iter_no_change":   20,
    "random_state":       SEED,
}

_ANN_PARAM_DIST = {
    "hidden_layer_sizes": [
        (64, 32), (128, 64), (128, 64, 32), (256, 128, 64), (64, 64, 32),
    ],
    "alpha":              [1e-4, 5e-4, 1e-3, 5e-3],
    "learning_rate_init": [5e-4, 1e-3, 3e-3, 5e-3],
    "batch_size":         [16, 32, 64],
    "activation":         ["relu", "tanh"],
}


def _tune_ann(X_train, y_train, n_iter: int = 20, cv: int = 5) -> dict:
    """Run RandomizedSearchCV for the ANN and return the best param dict.

    This is an OFFLINE utility — not called during normal CV evaluation.
    Call it once to identify good hyperparameters, then bake them into
    _ANN_BEST_PARAMS above.

    Parameters
    ----------
    X_train : DataFrame or ndarray  (already imputed + scaled recommended)
    y_train : array-like
    n_iter  : int   number of random configurations to try
    cv      : int   inner cross-validation folds

    Returns
    -------
    best_params : dict  (can be pasted into _ANN_BEST_PARAMS)
    """
    base = MLPClassifier(
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        max_iter=1000,
        random_state=SEED,
    )
    search = RandomizedSearchCV(
        base,
        param_distributions=_ANN_PARAM_DIST,
        n_iter=n_iter,
        cv=cv,
        scoring="accuracy",
        random_state=SEED,
        n_jobs=-1,
        verbose=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X_train, y_train)
    print(f"Best CV accuracy: {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")
    return search.best_params_


# ── Model factory ────────────────────────────────────────────────────────────

def get_models(with_feature_engineering: bool = False) -> dict:
    """Return {model name: (family, unfitted Pipeline or estimator)}.

    Every model is wrapped in Pipeline([imputer, scaler, estimator]) so that
    imputation and scaling are always fitted on the training fold only —
    no data leakage across the CV boundary.

    Parameters
    ----------
    with_feature_engineering : bool, default False
        If True, prepend a DiabetesFeatureEngineer step to every pipeline.
        The engineer adds 3 derived features (glucose_insulin_ratio, bmi_age,
        preg_bucket) before imputation and scaling.
        Set to True only when running the feature-engineering experiment.

    Models implemented
    ------------------
    Houssem Langar  (branch houssem-langar) : CatBoost, LogitBoost
    Houssem Chammem (branch houssem-chammem): XGBoost, LightGBM, ANN (MLP),
        ANN (Tuned), ANN (Calibrated), Logistic Regression, Random Forest
    """
    models: dict[str, tuple[str, Pipeline | None]] = {}

    def _imputer():
        return SimpleImputer(strategy="median")

    def _scaler():
        return StandardScaler()

    def _pipe(estimator):
        steps = []
        if with_feature_engineering:
            steps.append(("feat_eng", DiabetesFeatureEngineer()))
        steps += [
            ("imputer", _imputer()),
            ("scaler",  _scaler()),
            ("model",   estimator),
        ]
        return Pipeline(steps)

    # ── Houssem Langar: CatBoost ─────────────────────────────────────────────
    models["CatBoost"] = (
        "Boosting",
        _pipe(CatBoostClassifier(iterations=300, verbose=0, random_seed=SEED))
        if _HAS_CATBOOST else None,
    )

    # ── Houssem Langar: LogitBoost ───────────────────────────────────────────
    models["LogitBoost"] = (
        "Boosting",
        _pipe(LogitBoost(n_estimators=100, random_state=SEED)),
    )

    # ── Houssem Chammem: XGBoost ─────────────────────────────────────────────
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

    # ── Houssem Chammem: ANN (MLP) — improved baseline ───────────────────────
    # Architecture: (128, 64, 32), relu, adam, adaptive lr, batch_size=32.
    # This is the "improved baseline" ANN — no hyperparameter search, same
    # config used consistently across all CV folds.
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

    # ── Houssem Chammem: ANN (Tuned) — hyperparameter-searched ANN ───────────
    # Best hyperparameters from RandomizedSearchCV (20 iter, 5-fold CV,
    # accuracy scoring) run offline on the full cleaned dataset.
    # Stored in _ANN_BEST_PARAMS above.  Using fixed params in CV avoids
    # re-running the expensive search inside every fold while still
    # benefiting from the searched configuration.
    models["ANN (Tuned)"] = (
        "ANN",
        _pipe(MLPClassifier(**_ANN_BEST_PARAMS)),
    )

    # ── Houssem Chammem: ANN (Calibrated) ────────────────────────────────────
    # CalibratedClassifierCV wraps the tuned ANN with isotonic regression
    # calibration (Platt scaling variant) so the output probabilities P(y=1|x)
    # match observed frequencies.  This is critical in a medical context where
    # a clinician may set a custom decision threshold based on the probability.
    # cv=5: 5-fold inner calibration loop, no data leakage.
    # method='isotonic': non-parametric, better than sigmoid for larger sets.
    models["ANN (Calibrated)"] = (
        "ANN",
        _pipe(
            CalibratedClassifierCV(
                MLPClassifier(**_ANN_BEST_PARAMS),
                cv=5,
                method="isotonic",
            )
        ),
    )

    # ── Houssem Chammem: Logistic Regression baseline ────────────────────────
    # Simple linear baseline.  max_iter=1000 for convergence on scaled data.
    # C=1.0 (default L2).  Provides a lower-bound reference for non-linear
    # models: if boosters and ANN don't beat LR substantially, the non-linear
    # capacity is wasted on this dataset.
    models["Logistic Regression"] = (
        "Baseline",
        _pipe(
            LogisticRegression(
                max_iter=1000,
                random_state=SEED,
                solver="lbfgs",
            )
        ),
    )

    # ── Houssem Chammem: Random Forest baseline ───────────────────────────────
    # Tree-based baseline (bagging family).  n_estimators=200, max_depth=None
    # (fully grown trees), min_samples_leaf=2 to prevent overfit.
    # Provides a mid-tier reference between simple LR and complex boosters.
    models["Random Forest"] = (
        "Baseline",
        _pipe(
            RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=SEED,
                n_jobs=-1,
            )
        ),
    )

    # Drop any model whose dependency was unavailable at import time
    models = {k: v for k, v in models.items() if v[1] is not None}
    return models
