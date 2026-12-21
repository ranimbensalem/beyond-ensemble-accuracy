"""D9 XAI analysis — Houssem Chammem.

Explainability methods applied to the improved ANN (MLP) trained on the
Pima Indians Diabetes dataset:

  1. SHAP KernelExplainer  — model-agnostic, exact Shapley values estimated
                              via a background dataset (K-means summary of
                              training data).  Produces a summary beeswarm
                              plot and a mean absolute bar chart.
  2. Permutation Importance — model-agnostic, measures accuracy drop when
                               each feature is shuffled on the held-out test
                               set.  Fast, no additional dependency beyond
                               scikit-learn.
  3. Individual explanation  — SHAP waterfall plot for the single sample with
                               the highest predicted diabetic probability,
                               making the model's reasoning concrete.

Outputs saved to results/
--------------------------
  D9_xai_shap_summary.png          SHAP beeswarm (all test samples)
  D9_xai_shap_bar.png              Mean |SHAP| bar chart
  D9_xai_shap_waterfall.png        SHAP waterfall for most-at-risk patient
  D9_xai_permutation_importance.png  Permutation importance (test set)
  D9_xai_summary.csv               Numerical XAI table (mean |SHAP| + perm)

Usage
-----
    python D9/xai_analysis.py
    # or imported from analysis.py:
    from D9.xai_analysis import run_xai
"""

from __future__ import annotations

import sys
import pathlib
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from D9.load_dataset import load_dataset, FEATURE_COLS
from D9.run_experiments import get_models

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.base import clone as sk_clone
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

RESULTS_DIR = _ROOT / "results"
SEED = 42

# Pretty names for the 8 features (displayed on plots)
FEATURE_LABELS = {
    "Pregnancies":             "Pregnancies",
    "Glucose":                 "Glucose",
    "BloodPressure":           "Blood Pressure",
    "SkinThickness":           "Skin Thickness",
    "Insulin":                 "Insulin",
    "BMI":                     "BMI",
    "DiabetesPedigreeFunction": "Pedigree Fn.",
    "Age":                     "Age",
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _fit_ann_on_split(X_train, y_train):
    """Fit a fresh ANN pipeline on the given training split and return it."""
    models = get_models()
    if "ANN (MLP)" not in models:
        raise RuntimeError("ANN (MLP) not found in get_models().")
    _, pipe = models["ANN (MLP)"]
    fitted = sk_clone(pipe)
    fitted.fit(X_train, y_train)
    return fitted


def _predict_proba_fn(pipeline, X_array: np.ndarray) -> np.ndarray:
    """Wrapper: takes a raw numpy array, returns P(diabetic)."""
    df = pd.DataFrame(X_array, columns=FEATURE_COLS)
    return pipeline.predict_proba(df)[:, 1]


# ── SHAP ─────────────────────────────────────────────────────────────────────

def _run_shap(pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Compute SHAP values with KernelExplainer.

    Background: K-Means summary (50 centroids) of the training set — this
    makes KernelExplainer feasible on a CPU while preserving the marginal
    distributions well enough for a 768-row dataset.

    Returns
    -------
    shap_values : np.ndarray, shape (n_test, n_features)
    explainer   : shap.KernelExplainer
    """
    try:
        import shap
    except ImportError:
        raise ImportError(
            "shap is required for XAI analysis.  "
            "Install it with:  pip install shap"
        )

    print("    Building SHAP background (K-Means, 50 centroids)…")
    # Apply the pipeline's imputer+scaler to get a numeric background
    # for KernelExplainer (it needs a fixed-shape array, not raw NaN data).
    # We pass raw DataFrames to the pipeline's predict_proba, so the
    # background must also be in raw (pre-imputed) space.
    background = shap.kmeans(X_train.values.astype(float), 50)

    def _f(X_arr):
        return _predict_proba_fn(pipeline, X_arr)

    explainer = shap.KernelExplainer(_f, background)

    print(f"    Computing SHAP values for {len(X_test)} test samples…")
    # nsamples='auto' chooses a reasonable default (2*n_features+2048)
    shap_values = explainer.shap_values(X_test.values.astype(float), nsamples="auto")
    return shap_values, explainer


def plot_shap_summary(shap_values: np.ndarray, X_test: pd.DataFrame):
    """Beeswarm plot: each point is one test sample × one feature."""
    try:
        import shap
    except ImportError:
        return

    labels = [FEATURE_LABELS[c] for c in FEATURE_COLS]
    fig, ax = plt.subplots(figsize=(9, 6))

    shap.summary_plot(
        shap_values,
        X_test.values,
        feature_names=labels,
        show=False,
        plot_type="dot",
    )
    plt.title("SHAP Summary — ANN (MLP) on D9 (Pima Diabetes)", fontsize=12, pad=10)
    plt.tight_layout()
    out = RESULTS_DIR / "D9_xai_shap_summary.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"    Saved: {out}")


def plot_shap_bar(shap_values: np.ndarray):
    """Mean absolute SHAP value per feature (bar chart)."""
    labels = [FEATURE_LABELS[c] for c in FEATURE_COLS]
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(
        [labels[i] for i in order],
        mean_abs[order],
        color="#4C72B0",
        edgecolor="white",
        linewidth=0.5,
    )
    for bar in bars:
        ax.text(
            bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.4f}", va="center", fontsize=8,
        )
    ax.set_xlabel("Mean |SHAP value|  (impact on P(diabetic))")
    ax.set_title("SHAP Feature Importance — ANN (MLP) on D9", fontsize=12)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    fig.tight_layout()
    out = RESULTS_DIR / "D9_xai_shap_bar.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"    Saved: {out}")


def plot_shap_waterfall(shap_values: np.ndarray, X_test: pd.DataFrame,
                        pipeline, base_value: float):
    """Waterfall plot for the test sample with the highest P(diabetic)."""
    try:
        import shap
    except ImportError:
        return

    labels = [FEATURE_LABELS[c] for c in FEATURE_COLS]
    probs = pipeline.predict_proba(X_test)[:, 1]
    idx = int(np.argmax(probs))
    prob = probs[idx]

    exp = shap.Explanation(
        values=shap_values[idx],
        base_values=base_value,
        data=X_test.values[idx],
        feature_names=labels,
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    shap.plots.waterfall(exp, show=False, max_display=8)
    plt.title(
        f"SHAP Waterfall — most-at-risk patient (P={prob:.3f})",
        fontsize=11, pad=8,
    )
    plt.tight_layout()
    out = RESULTS_DIR / "D9_xai_shap_waterfall.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"    Saved: {out}")
    return idx, prob, X_test.iloc[idx]


# ── Permutation Importance ────────────────────────────────────────────────────

def run_permutation_importance(pipeline, X_test: pd.DataFrame, y_test: pd.Series):
    """Permutation importance on the test set (accuracy drop)."""
    print("    Computing permutation importance (n_repeats=30)…")
    result = permutation_importance(
        pipeline, X_test, y_test,
        n_repeats=30,
        scoring="accuracy",
        random_state=SEED,
        n_jobs=-1,
    )
    labels = [FEATURE_LABELS[c] for c in FEATURE_COLS]
    importances_mean = result.importances_mean
    importances_std  = result.importances_std
    order = np.argsort(importances_mean)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        [labels[i] for i in order],
        importances_mean[order],
        xerr=importances_std[order],
        color="#DD8452",
        ecolor="gray",
        capsize=3,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Mean accuracy drop when feature is permuted")
    ax.set_title("Permutation Importance — ANN (MLP) on D9", fontsize=12)
    fig.tight_layout()
    out = RESULTS_DIR / "D9_xai_permutation_importance.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"    Saved: {out}")

    return pd.DataFrame({
        "feature":          FEATURE_COLS,
        "feature_label":    labels,
        "perm_importance":  importances_mean,
        "perm_std":         importances_std,
    }).sort_values("perm_importance", ascending=False).reset_index(drop=True)


# ── Summary CSV ───────────────────────────────────────────────────────────────

def save_xai_summary(shap_values: np.ndarray, perm_df: pd.DataFrame):
    """Merge mean |SHAP| and permutation importance into one CSV."""
    labels = [FEATURE_LABELS[c] for c in FEATURE_COLS]
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    shap_df = pd.DataFrame({
        "feature":       FEATURE_COLS,
        "feature_label": labels,
        "mean_abs_shap": mean_abs_shap,
    })

    summary = shap_df.merge(
        perm_df[["feature", "perm_importance", "perm_std"]],
        on="feature",
        how="left",
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    summary = summary.round(5)

    out = RESULTS_DIR / "D9_xai_summary.csv"
    summary.to_csv(out, index=False)
    print(f"    Saved: {out}")
    print("\n── XAI summary (mean |SHAP| + permutation importance) ──")
    print(summary[["feature_label", "mean_abs_shap", "perm_importance"]].to_string(index=False))
    return summary


# ── Main entry point ──────────────────────────────────────────────────────────

def run_xai() -> dict:
    """Full XAI pipeline. Returns a dict with key results for the report."""
    print("\n=== XAI Analysis — ANN (MLP) on D9 ===")

    # 1. Load data
    print("  Loading dataset…")
    X, y = load_dataset("D9")

    # 2. Single 80/20 stratified split (reproducible; dedicated to XAI)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(sss.split(X, y))
    X_train = X.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    X_test  = X.iloc[test_idx].reset_index(drop=True)
    y_test  = y.iloc[test_idx].reset_index(drop=True)
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    # 3. Fit ANN
    print("  Training ANN (MLP)…")
    pipeline = _fit_ann_on_split(X_train, y_train)
    test_acc = (pipeline.predict(X_test) == y_test).mean()
    print(f"  Test accuracy on this split: {test_acc:.4f}")

    # 4. SHAP
    print("  SHAP KernelExplainer…")
    shap_values, explainer = _run_shap(pipeline, X_train, X_test)
    base_value = float(explainer.expected_value)
    print(f"  SHAP base value (mean P(diabetic) over background): {base_value:.4f}")

    plot_shap_summary(shap_values, X_test)
    plot_shap_bar(shap_values)
    waterfall_result = plot_shap_waterfall(shap_values, X_test, pipeline, base_value)

    # 5. Permutation importance
    print("  Permutation importance…")
    perm_df = run_permutation_importance(pipeline, X_test, y_test)

    # 6. Summary CSV
    print("  Saving XAI summary CSV…")
    xai_summary = save_xai_summary(shap_values, perm_df)

    # Gather top-3 features by SHAP for use in report
    top3_shap = xai_summary.head(3)["feature_label"].tolist()
    top3_perm = perm_df.head(3)["feature_label"].tolist()

    if waterfall_result is not None:
        wf_idx, wf_prob, wf_sample = waterfall_result
    else:
        wf_idx, wf_prob, wf_sample = None, None, None

    print("\n  XAI analysis complete.")
    return {
        "test_accuracy":  test_acc,
        "base_value":     base_value,
        "shap_values":    shap_values,
        "perm_df":        perm_df,
        "xai_summary":    xai_summary,
        "top3_shap":      top3_shap,
        "top3_perm":      top3_perm,
        "waterfall_idx":  wf_idx,
        "waterfall_prob": wf_prob,
        "waterfall_sample": wf_sample,
        "X_test":         X_test,
        "y_test":         y_test,
    }


if __name__ == "__main__":
    run_xai()
