"""D9 experiment runner — Houssem Chammem.

Runs all models from src/models.get_models() on the Pima Indians Diabetes
dataset under three evaluation protocols:

  strict         : RepeatedStratifiedKFold(n_splits=5, n_repeats=3, seed=42)
                   → 15 splits; each Pipeline fitted on training fold only.
                   Zeros converted to NaN, duplicates removed (clean data).

  strict+feat_eng: Same as strict but with DiabetesFeatureEngineer prepended
                   to every pipeline (adds 3 derived features before imputation).

  paperlike      : Single stratified 80/20 split.  Duplicates kept, global
                   scaling (mimics the paper's methodology).

Additionally computes for each model on a held-out 80/20 split:
  - Optimal decision threshold (maximises F1 on PR curve)
  - Calibration quality: Brier score and reliability diagram (saved as PNG)

Metrics per split
-----------------
  accuracy, precision (weighted), recall (weighted), F1 (weighted),
  ROC-AUC, PR-AUC, fit_time, train_accuracy

Output
------
  results/results_houssemC.csv         raw per-fold metrics (all protocols)
  results/D9_optimal_thresholds.csv    best threshold + F1 per model
  results/D9_calibration_brier.csv     Brier score per model (lower = better)
  results/D9_calibration_diagram.png   reliability diagram (all models)

Usage
-----
    python D9/run_experiments.py
"""

from __future__ import annotations

import sys
import time
import pathlib
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedShuffleSplit,
    learning_curve,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.calibration import calibration_curve
from sklearn.base import clone as sk_clone

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from D9.load_dataset import load_dataset, FEATURE_COLS
from src.models import get_models, find_optimal_threshold

warnings.filterwarnings("ignore")

SEED = 42
RESULTS_PATH = _ROOT / "results" / "results_houssemC.csv"
RESULTS_DIR  = _ROOT / "results"

COLUMNS = [
    "dataset", "model", "family", "protocol", "split",
    "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
    "fit_time", "train_accuracy",
]


# ── Metric helpers ────────────────────────────────────────────────────────────

def _metrics(pipeline, X_train, y_train, X_test, y_test) -> dict:
    """Fit pipeline on train, compute all metrics on test."""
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
        "accuracy":       accuracy_score(y_test, y_pred),
        "precision":      precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall":         recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1":             f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "roc_auc":        roc,
        "pr_auc":         pr,
        "fit_time":       fit_time,
        "train_accuracy": accuracy_score(y_train, y_train_pred),
    }


# ── Protocol: strict ──────────────────────────────────────────────────────────

def run_strict(X: pd.DataFrame, y: pd.Series,
               label: str = "strict",
               with_fe: bool = False) -> list[dict]:
    """RepeatedStratifiedKFold (5×3=15), pipeline-local preprocessing."""
    print(f"\n=== Protocol: {label.upper()} ===")
    models = get_models(with_feature_engineering=with_fe)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    rows = []
    for model_name, (family, pipeline) in models.items():
        print(f"  {model_name} ...", end=" ", flush=True)
        split_accs = []
        for split_idx, (train_idx, test_idx) in enumerate(cv.split(X, y)):
            X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
            y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
            m = _metrics(sk_clone(pipeline), X_tr, y_tr, X_te, y_te)
            m.update({
                "dataset":  "D9",
                "model":    model_name,
                "family":   family,
                "protocol": label,
                "split":    split_idx + 1,
            })
            rows.append(m)
            split_accs.append(m["accuracy"])
        mean_acc = np.mean(split_accs)
        std_acc  = np.std(split_accs)
        print(f"acc={mean_acc:.4f} ± {std_acc:.4f}")
    return rows


# ── Protocol: paper-like ──────────────────────────────────────────────────────

def run_paperlike(X_raw: pd.DataFrame, y_raw: pd.Series) -> list[dict]:
    """Single 80/20 split; duplicates kept; global scaling."""
    print("\n=== Protocol: PAPER-LIKE ===")
    csv_candidates = list((_HERE / "data").glob("*.csv"))
    if not csv_candidates:
        print("  [SKIP] no CSV found, cannot run paper-like protocol.")
        return []

    df_raw = pd.read_csv(csv_candidates[0])
    from D9.load_dataset import TARGET_COL
    X_pl = df_raw[FEATURE_COLS].copy()
    y_pl = df_raw[TARGET_COL].copy()

    scaler_global = StandardScaler()
    X_pl_scaled = pd.DataFrame(
        scaler_global.fit_transform(X_pl), columns=FEATURE_COLS,
    )

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(sss.split(X_pl_scaled, y_pl))
    X_tr, X_te = X_pl_scaled.iloc[train_idx], X_pl_scaled.iloc[test_idx]
    y_tr, y_te = y_pl.iloc[train_idx], y_pl.iloc[test_idx]

    models = get_models()
    rows = []
    for model_name, (family, pipeline) in models.items():
        print(f"  {model_name} ...", end=" ", flush=True)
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


# ── Optimal threshold analysis ────────────────────────────────────────────────

def run_threshold_analysis(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Find the F1-maximising decision threshold for each model.

    Uses a fixed 80/20 stratified split (the same seed as the XAI split)
    so results are deterministic and comparable across runs.

    For each model:
      1. Fit the pipeline on X_train.
      2. Predict probabilities on X_test.
      3. Scan the PR curve for the threshold that maximises F1.
      4. Compute accuracy, recall, precision at that threshold.
      5. Compare to the default 0.5 threshold.

    Output: D9_optimal_thresholds.csv
    """
    print("\n=== Optimal threshold analysis ===")
    models = get_models()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(sss.split(X, y))
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

    records = []
    for model_name, (family, pipeline) in models.items():
        print(f"  {model_name} ...", end=" ", flush=True)
        pipe = sk_clone(pipeline)
        pipe.fit(X_tr, y_tr)
        if not hasattr(pipe, "predict_proba"):
            print("no predict_proba, skip")
            continue
        y_prob = pipe.predict_proba(X_te)[:, 1]

        # Default threshold = 0.5
        y_pred_05 = (y_prob >= 0.5).astype(int)
        f1_05  = f1_score(y_te, y_pred_05, zero_division=0)
        acc_05 = accuracy_score(y_te, y_pred_05)
        rec_05 = recall_score(y_te, y_pred_05, zero_division=0)
        pre_05 = precision_score(y_te, y_pred_05, zero_division=0)

        # Optimal threshold
        best_thresh, best_f1 = find_optimal_threshold(y_te, y_prob)
        y_pred_opt = (y_prob >= best_thresh).astype(int)
        acc_opt = accuracy_score(y_te, y_pred_opt)
        rec_opt = recall_score(y_te, y_pred_opt, zero_division=0)
        pre_opt = precision_score(y_te, y_pred_opt, zero_division=0)

        records.append({
            "model":          model_name,
            "family":         family,
            "threshold_05":   0.50,
            "f1_at_05":       round(f1_05,  4),
            "acc_at_05":      round(acc_05, 4),
            "recall_at_05":   round(rec_05, 4),
            "precision_at_05": round(pre_05, 4),
            "optimal_threshold": round(best_thresh, 4),
            "f1_at_opt":      round(best_f1, 4),
            "acc_at_opt":     round(acc_opt, 4),
            "recall_at_opt":  round(rec_opt, 4),
            "precision_at_opt": round(pre_opt, 4),
            "f1_gain_pp":     round((best_f1 - f1_05) * 100, 2),
        })
        print(
            f"thresh=0.50 → F1={f1_05:.4f} | "
            f"opt_thresh={best_thresh:.3f} → F1={best_f1:.4f} "
            f"(Δ={best_f1 - f1_05:+.4f})"
        )

    df = pd.DataFrame(records)
    out = RESULTS_DIR / "D9_optimal_thresholds.csv"
    df.to_csv(out, index=False)
    print(f"  Saved: {out}")
    return df


# ── Calibration analysis ──────────────────────────────────────────────────────

def run_calibration_analysis(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Brier score + reliability diagram for all models.

    Lower Brier score = better calibrated probabilities.
    The reliability diagram shows how well the predicted probabilities
    match observed frequencies (perfect = diagonal line).

    Output: D9_calibration_brier.csv, D9_calibration_diagram.png
    """
    print("\n=== Calibration analysis ===")
    models = get_models()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(sss.split(X, y))
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

    records = []
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", linewidth=1)

    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
    for (model_name, (family, pipeline)), color in zip(models.items(), colors):
        print(f"  {model_name} ...", end=" ", flush=True)
        pipe = sk_clone(pipeline)
        pipe.fit(X_tr, y_tr)
        if not hasattr(pipe, "predict_proba"):
            print("no predict_proba, skip")
            continue
        y_prob = pipe.predict_proba(X_te)[:, 1]
        brier = brier_score_loss(y_te, y_prob)

        # Reliability curve (n_bins=10)
        prob_true, prob_pred = calibration_curve(y_te, y_prob, n_bins=10)
        ax.plot(prob_pred, prob_true, "o-", color=color,
                label=f"{model_name} (B={brier:.4f})", linewidth=1.5, markersize=4)

        records.append({
            "model":        model_name,
            "family":       family,
            "brier_score":  round(brier, 5),
        })
        print(f"Brier={brier:.5f}")

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives (observed)")
    ax.set_title("D9 — Calibration Reliability Diagram")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    out_fig = RESULTS_DIR / "D9_calibration_diagram.png"
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_fig}")

    df = pd.DataFrame(records).sort_values("brier_score").reset_index(drop=True)
    out_csv = RESULTS_DIR / "D9_calibration_brier.csv"
    df.to_csv(out_csv, index=False)
    print(f"  Saved: {out_csv}")
    return df


# ── Learning curves ───────────────────────────────────────────────────────────

def run_learning_curves(X: pd.DataFrame, y: pd.Series):
    """Plot learning curves for ANN (MLP) and CatBoost.

    Learning curves show how test-set accuracy evolves as more training
    data is added. If the ANN curve has a steeper positive slope than the
    booster, it benefits more from additional data — an argument for neural
    networks at larger scale.

    Output: results/D9_learning_curves.png
    """
    print("\n=== Learning curves ===")
    models = get_models()
    target_names = ["ANN (MLP)", "CatBoost", "Logistic Regression", "Random Forest"]
    target_models = {k: v for k, v in models.items() if k in target_names}

    if not target_models:
        print("  [SKIP] target models not available.")
        return

    train_sizes = np.linspace(0.15, 1.0, 10)
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = {
        "ANN (MLP)":           "#DD8452",
        "CatBoost":            "#4C72B0",
        "Logistic Regression": "#55A868",
        "Random Forest":       "#C44E52",
    }

    for model_name, (family, pipeline) in target_models.items():
        print(f"  {model_name} ...", end=" ", flush=True)
        try:
            train_sz, train_sc, test_sc = learning_curve(
                sk_clone(pipeline), X, y,
                train_sizes=train_sizes,
                cv=5,
                scoring="accuracy",
                random_state=SEED,
                n_jobs=-1,
            )
            test_mean = test_sc.mean(axis=1)
            test_std  = test_sc.std(axis=1)
            color = colors.get(model_name, None)
            ax.plot(train_sz, test_mean, "o-", color=color,
                    label=model_name, linewidth=2, markersize=5)
            ax.fill_between(train_sz,
                            test_mean - test_std,
                            test_mean + test_std,
                            alpha=0.15, color=color)
            print(f"max_test_acc={test_mean.max():.4f}")
        except Exception as exc:
            print(f"failed: {exc}")

    ax.set_xlabel("Training set size")
    ax.set_ylabel("CV accuracy (mean ± 1 std)")
    ax.set_title("D9 — Learning Curves (5-fold CV)")
    ax.legend()
    ax.set_ylim(0.55, 0.95)
    ax.axhline(0.755, color="red", linestyle="--", linewidth=1,
               label="Paper ref (75.5 %)")
    ax.legend()
    fig.tight_layout()
    out = RESULTS_DIR / "D9_learning_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading D9 dataset...")
    X, y = load_dataset("D9")

    # 1. Standard strict CV
    rows_strict = run_strict(X, y, label="strict", with_fe=False)

    # 2. Strict CV with feature engineering
    rows_fe = run_strict(X, y, label="strict_feat_eng", with_fe=True)

    # 3. Paper-like (single split, global scaling, raw zeros)
    rows_paperlike = run_paperlike(X, y)

    # 4. Save all CV results
    all_rows = rows_strict + rows_fe + rows_paperlike
    df = pd.DataFrame(all_rows, columns=COLUMNS)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_PATH, index=False)
    print(f"\nResults saved → {RESULTS_PATH}  ({len(df)} rows)")

    # Quick summary
    summary = (
        df.groupby(["model", "protocol"])["accuracy"]
        .agg(["mean", "std"])
        .round(4)
    )
    print("\n── Accuracy summary ──────────────────────────────")
    print(summary.to_string())

    # 5. Optimal threshold analysis
    threshold_df = run_threshold_analysis(X, y)

    # 6. Calibration analysis
    calibration_df = run_calibration_analysis(X, y)

    # 7. Learning curves
    run_learning_curves(X, y)

    return df, threshold_df, calibration_df


if __name__ == "__main__":
    main()
