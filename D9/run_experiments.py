"""D9 experiment runner — Houssem Chammem.

Runs all models available in src/models.get_models() on the Pima Indians
Diabetes dataset under two evaluation protocols:

  strict     : RepeatedStratifiedKFold(n_splits=5, n_repeats=3, seed=42)
               → 15 splits; each Pipeline fitted on training fold only.
               Zeros already converted to NaN and duplicates already removed
               by load_dataset() before any split.

  paperlike  : Single stratified 80/20 split.  Duplicates kept, scaling
               applied to the whole dataset before splitting (mimics the
               paper's methodology as closely as possible from the README).

Metrics per split
-----------------
  accuracy, precision (weighted), recall (weighted), F1 (weighted),
  ROC-AUC (macro OvR), PR-AUC (average precision, macro), fit_time, train_accuracy

Output
------
  results/D9.csv   — columns match COLUMNS in src/evaluate.py

Usage
-----
    python D9/run_experiments.py
    # or from repo root:
    python -m D9.run_experiments
"""

from __future__ import annotations

import sys
import time
import pathlib
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

# Allow running as a script from the repo root or from D9/
_HERE = pathlib.Path(__file__).resolve().parent          # D9/
_ROOT = _HERE.parent                                     # repo root
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from D9.load_dataset import load_dataset
from src.models import get_models as _shared_models


def improved_ann():
    """The improved ANN of D9 (Houssem Chammem): 3 hidden layers instead of 2.
    Only used on D9, the shared ANN in src/models.py stays the same for everybody."""
    return MLPClassifier(
        hidden_layer_sizes=(128, 64, 32), activation="relu", solver="adam",
        alpha=5e-4, batch_size=32, learning_rate="adaptive", learning_rate_init=1e-3,
        max_iter=1000, early_stopping=True, validation_fraction=0.15,
        n_iter_no_change=20, random_state=42)


def get_models():
    """The shared src/models.py gives plain models: wrap each one in
    Pipeline([imputer, scaler, model]), as this script expects.
    On D9 the ANN is replaced by the improved one."""
    models = _shared_models()
    models["ANN (MLP)"] = ("ANN", improved_ann())
    return {name: (family, Pipeline([("imputer", SimpleImputer(strategy="median")),
                                     ("scaler", StandardScaler()),
                                     ("model", model)]))
            for name, (family, model) in models.items()}

warnings.filterwarnings("ignore")

SEED = 42
RESULTS_PATH = _ROOT / "results" / "D9.csv"

COLUMNS = [
    "dataset", "model", "family", "protocol", "split",
    "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
    "fit_time", "train_accuracy",
]


# ── Metric helpers ───────────────────────────────────────────────────────────

def _metrics(pipeline, X_train, y_train, X_test, y_test):
    """Fit pipeline, time it, then return a dict of all required metrics."""
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    y_pred = pipeline.predict(X_test)
    y_prob = (
        pipeline.predict_proba(X_test)[:, 1]
        if hasattr(pipeline, "predict_proba")
        else None
    )
    y_train_pred = pipeline.predict(X_train)

    roc = roc_auc_score(y_test, y_prob) if y_prob is not None else np.nan
    pr  = average_precision_score(y_test, y_prob) if y_prob is not None else np.nan

    return {
        "accuracy":      accuracy_score(y_test, y_pred),
        "precision":     precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall":        recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1":            f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "roc_auc":       roc,
        "pr_auc":        pr,
        "fit_time":      fit_time,
        "train_accuracy": accuracy_score(y_train, y_train_pred),
    }


# ── Protocol: strict ─────────────────────────────────────────────────────────

def run_strict(X: pd.DataFrame, y: pd.Series) -> list[dict]:
    """RepeatedStratifiedKFold, 5×3 = 15 splits, pipeline fitted per fold."""
    print("\n=== Protocol: STRICT ===")
    models = get_models()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    rows = []
    for model_name, (family, pipeline) in models.items():
        print(f"  {model_name} ...", end=" ", flush=True)
        split_metrics = []
        for split_idx, (train_idx, test_idx) in enumerate(cv.split(X, y)):
            X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
            y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
            from sklearn.base import clone as sk_clone
            pipe_clone = sk_clone(pipeline)
            m = _metrics(pipe_clone, X_tr, y_tr, X_te, y_te)
            m.update({
                "dataset":  "D9",
                "model":    model_name,
                "family":   family,
                "protocol": "strict",
                "split":    split_idx + 1,
            })
            rows.append(m)
            split_metrics.append(m["accuracy"])
        mean_acc = np.mean(split_metrics)
        std_acc  = np.std(split_metrics)
        print(f"acc={mean_acc:.4f} ± {std_acc:.4f}")
    return rows


# ── Protocol: paper-like ─────────────────────────────────────────────────────

def run_paperlike(X_raw: pd.DataFrame, y_raw: pd.Series) -> list[dict]:
    """Single 80/20 split; duplicates kept; scaling on the whole dataset.

    'Paper-like' means we replicate the conditions described in the original
    paper as faithfully as possible: no duplicate removal, global scaler,
    single split.  The models' internal pipelines have an imputer; we replace
    the scaler step with a pre-fitted global one to match this protocol.
    """
    print("\n=== Protocol: PAPER-LIKE ===")

    # Reload the raw data WITH duplicates and without zero→NaN conversion
    # so this protocol truly mirrors the paper's preprocessing
    # (zeros treated as literal values, duplicates kept).
    csv_candidates = list((_HERE / "data").glob("*.csv"))
    if not csv_candidates:
        print("  [SKIP] no CSV found, cannot run paper-like protocol.")
        return []

    df_raw = pd.read_csv(csv_candidates[0])
    from D9.load_dataset import FEATURE_COLS, TARGET_COL
    X_pl = df_raw[FEATURE_COLS].copy()
    y_pl = df_raw[TARGET_COL].copy()

    # Scale the WHOLE dataset before splitting (paper-like: global scaler)
    scaler_global = StandardScaler()
    X_pl_scaled = pd.DataFrame(
        scaler_global.fit_transform(X_pl),
        columns=FEATURE_COLS,
    )

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(sss.split(X_pl_scaled, y_pl))
    X_tr = X_pl_scaled.iloc[train_idx]
    X_te = X_pl_scaled.iloc[test_idx]
    y_tr = y_pl.iloc[train_idx]
    y_te = y_pl.iloc[test_idx]

    models = get_models()
    rows = []
    for model_name, (family, pipeline) in models.items():
        print(f"  {model_name} ...", end=" ", flush=True)
        # Build a pipeline with only an imputer (scaling already done globally)
        from sklearn.base import clone as sk_clone
        inner_model = sk_clone(pipeline.named_steps["model"])
        paperlike_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model",   inner_model),
        ])
        m = _metrics(paperlike_pipe, X_tr, y_tr, X_te, y_te)
        m.update({
            "dataset":  "D9",
            "model":    model_name,
            "family":   family,
            "protocol": "paperlike",
            "split":    1,
        })
        rows.append(m)
        print(f"acc={m['accuracy']:.4f}")
    return rows


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading D9 dataset...")
    X, y = load_dataset("D9")

    rows_strict    = run_strict(X, y)
    rows_paperlike = run_paperlike(X, y)

    all_rows = rows_strict + rows_paperlike
    df = pd.DataFrame(all_rows, columns=COLUMNS)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_PATH, index=False)
    print(f"\nResults saved → {RESULTS_PATH}  ({len(df)} rows)")

    # Quick summary table
    summary = (
        df.groupby(["model", "protocol"])["accuracy"]
        .agg(["mean", "std"])
        .round(4)
    )
    print("\n── Accuracy summary ──────────────────────────────")
    print(summary.to_string())
    return df


if __name__ == "__main__":
    main()
