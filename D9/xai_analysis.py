"""D9 XAI analysis — Houssem Chammem.

Explainability methods applied to multiple models trained on the
Pima Indians Diabetes dataset.

Methods
-------
  1. SHAP KernelExplainer (ANN)
     Model-agnostic; Shapley values via K-Means background (50 centroids).
     Outputs: summary beeswarm, mean |SHAP| bar, waterfall (most-at-risk).

  2. SHAP TreeExplainer (CatBoost, XGBoost)
     Native fast tree SHAP; exact Shapley values in O(TLD) time.
     Outputs: summary beeswarm + bar per model; cross-model comparison bar.

  3. Permutation Importance (ANN)
     Accuracy drop when each feature is shuffled (n_repeats=30).
     Outputs: bar chart with ±1 std error bars.

  4. Error analysis
     Identify test-set patients misclassified by ALL models simultaneously.
     Outputs: D9_error_analysis.csv (feature values + true label + each
     model's prediction), D9_error_profile.png (mean feature values of
     hard cases vs easy cases).

  5. SHAP per-patient CSV
     For every test-set patient: top-2 SHAP features + their values +
     model prediction + true label — directly usable for clinical audit.
     Output: D9_shap_per_patient.csv

Outputs saved to results/
--------------------------
  D9_xai_shap_summary.png            SHAP beeswarm (ANN, all test samples)
  D9_xai_shap_bar.png                Mean |SHAP| bar (ANN)
  D9_xai_shap_waterfall.png          SHAP waterfall — most-at-risk patient
  D9_xai_permutation_importance.png  Permutation importance (ANN)
  D9_xai_summary.csv                 Numerical XAI table (ANN SHAP + perm)
  D9_xai_tree_shap_catboost.png      SHAP summary — CatBoost
  D9_xai_tree_shap_xgboost.png       SHAP summary — XGBoost
  D9_xai_tree_shap_comparison.png    Cross-model mean |SHAP| comparison
  D9_error_analysis.csv              Hard cases misclassified by all models
  D9_error_profile.png               Feature profile: hard vs easy cases
  D9_shap_per_patient.csv            Per-patient top-2 SHAP explanation

Usage
-----
    python D9/xai_analysis.py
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
from src.models import get_models

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.base import clone as sk_clone
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

RESULTS_DIR = _ROOT / "results"
SEED = 42

FEATURE_LABELS = {
    "Pregnancies":              "Pregnancies",
    "Glucose":                  "Glucose",
    "BloodPressure":            "Blood Pressure",
    "SkinThickness":            "Skin Thickness",
    "Insulin":                  "Insulin",
    "BMI":                      "BMI",
    "DiabetesPedigreeFunction": "Pedigree Fn.",
    "Age":                      "Age",
}

_LABELS = [FEATURE_LABELS[c] for c in FEATURE_COLS]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fit_model(name: str, X_train, y_train):
    """Fit a fresh clone of the named model and return it."""
    models = get_models()
    if name not in models:
        raise RuntimeError(f"{name} not found in get_models().")
    _, pipe = models[name]
    fitted = sk_clone(pipe)
    fitted.fit(X_train, y_train)
    return fitted


def _predict_proba_fn(pipeline, X_array: np.ndarray) -> np.ndarray:
    """Wrapper: raw array → P(diabetic), handling DataFrame pipelines."""
    df = pd.DataFrame(X_array, columns=FEATURE_COLS)
    return pipeline.predict_proba(df)[:, 1]


# ── Method 1: SHAP KernelExplainer (ANN) ─────────────────────────────────────

def _run_shap_kernel(pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame):
    """SHAP KernelExplainer with K-Means background (50 centroids)."""
    try:
        import shap
    except ImportError:
        raise ImportError("pip install shap")

    print("    Building SHAP background (K-Means, 50 centroids)…")
    background = shap.kmeans(X_train.values.astype(float), 50)

    def _f(X_arr):
        return _predict_proba_fn(pipeline, X_arr)

    explainer = shap.KernelExplainer(_f, background)
    print(f"    Computing SHAP values for {len(X_test)} test samples…")
    shap_values = explainer.shap_values(X_test.values.astype(float), nsamples="auto")
    return shap_values, explainer


def plot_shap_summary(shap_values, X_test, suffix="ann",
                      title="SHAP Summary — ANN (MLP) on D9"):
    try:
        import shap
    except ImportError:
        return
    shap.summary_plot(
        shap_values, X_test.values, feature_names=_LABELS,
        show=False, plot_type="dot",
    )
    plt.title(title, fontsize=11, pad=8)
    plt.tight_layout()
    out = RESULTS_DIR / f"D9_xai_shap_summary_{suffix}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"    Saved: {out}")


def plot_shap_bar(shap_values: np.ndarray, suffix="ann",
                  title="SHAP Feature Importance — ANN (MLP) on D9"):
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh([_LABELS[i] for i in order], mean_abs[order],
                   color="#4C72B0", edgecolor="white", linewidth=0.5)
    for bar in bars:
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.4f}", va="center", fontsize=8)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    out = RESULTS_DIR / f"D9_xai_shap_bar_{suffix}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"    Saved: {out}")
    return mean_abs


def plot_shap_waterfall(shap_values, X_test, pipeline, base_value):
    try:
        import shap
    except ImportError:
        return None, None, None
    probs = pipeline.predict_proba(X_test)[:, 1]
    idx   = int(np.argmax(probs))
    prob  = probs[idx]
    exp = shap.Explanation(
        values=shap_values[idx], base_values=base_value,
        data=X_test.values[idx], feature_names=_LABELS,
    )
    shap.plots.waterfall(exp, show=False, max_display=8)
    plt.title(f"SHAP Waterfall — most-at-risk patient (P={prob:.3f})",
              fontsize=11, pad=8)
    plt.tight_layout()
    out = RESULTS_DIR / "D9_xai_shap_waterfall.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"    Saved: {out}")
    return idx, prob, X_test.iloc[idx]


# ── Method 2: SHAP TreeExplainer (CatBoost, XGBoost) ─────────────────────────

def run_tree_shap(model_name: str, X_train, y_train, X_test,
                  color: str = "#4C72B0") -> np.ndarray | None:
    """Compute TreeExplainer SHAP values for a booster model.

    TreeExplainer is orders of magnitude faster than KernelExplainer and
    gives exact Shapley values by exploiting the tree structure.

    Returns mean_abs_shap array (n_features,) or None if unavailable.
    """
    try:
        import shap
    except ImportError:
        print(f"    [SKIP] shap not installed — {model_name}")
        return None

    print(f"    SHAP TreeExplainer — {model_name}…")
    pipeline = _fit_model(model_name, X_train, y_train)

    # Extract the raw booster from the sklearn pipeline
    inner = pipeline.named_steps["model"]

    try:
        explainer = shap.TreeExplainer(inner)
    except Exception as exc:
        print(f"    [WARN] TreeExplainer failed for {model_name}: {exc}")
        return None

    # Pass the already-preprocessed (imputed+scaled) test data to the booster
    # We need to transform X_test through imputer+scaler first
    steps_before_model = [
        (name, step)
        for name, step in pipeline.steps
        if name != "model"
    ]
    X_transformed = X_test.copy()
    for _, step in steps_before_model:
        X_transformed = step.transform(X_transformed)

    sv = explainer.shap_values(X_transformed)
    # For binary classification, some versions return a list [neg, pos]
    if isinstance(sv, list):
        sv = sv[1]

    suffix  = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    title_s = f"SHAP Summary — {model_name} on D9"
    title_b = f"SHAP Feature Importance — {model_name}"

    # Beeswarm
    import shap as _shap
    _shap.summary_plot(sv, X_transformed,
                       feature_names=_LABELS, show=False, plot_type="dot")
    plt.title(title_s, fontsize=11, pad=8)
    plt.tight_layout()
    out = RESULTS_DIR / f"D9_xai_tree_shap_{suffix}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"    Saved: {out}")

    # Bar
    mean_abs = np.abs(sv).mean(axis=0)
    return mean_abs


def plot_tree_shap_comparison(shap_dict: dict[str, np.ndarray]):
    """Side-by-side mean |SHAP| bar chart: ANN vs CatBoost vs XGBoost."""
    if len(shap_dict) < 2:
        return
    names  = list(shap_dict.keys())
    colors = ["#DD8452", "#4C72B0", "#55A868", "#C44E52"]
    x = np.arange(len(_LABELS))
    width = 0.8 / len(names)

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (name, vals) in enumerate(shap_dict.items()):
        offset = (i - len(names) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width,
               label=name, color=colors[i % len(colors)],
               edgecolor="white", linewidth=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels(_LABELS, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Mean |SHAP value|")
    ax.set_title("D9 — Cross-model SHAP Feature Importance Comparison")
    ax.legend()
    fig.tight_layout()
    out = RESULTS_DIR / "D9_xai_tree_shap_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"    Saved: {out}")


# ── Method 3: Permutation Importance (ANN) ───────────────────────────────────

def run_permutation_importance(pipeline, X_test, y_test) -> pd.DataFrame:
    print("    Computing permutation importance (n_repeats=30)…")
    result = permutation_importance(
        pipeline, X_test, y_test,
        n_repeats=30, scoring="accuracy",
        random_state=SEED, n_jobs=-1,
    )
    imp_mean = result.importances_mean
    imp_std  = result.importances_std
    order = np.argsort(imp_mean)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([_LABELS[i] for i in order], imp_mean[order],
            xerr=imp_std[order], color="#DD8452",
            ecolor="gray", capsize=3, edgecolor="white", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Mean accuracy drop when feature is permuted")
    ax.set_title("Permutation Importance — ANN (MLP) on D9", fontsize=12)
    fig.tight_layout()
    out = RESULTS_DIR / "D9_xai_permutation_importance.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"    Saved: {out}")

    return pd.DataFrame({
        "feature":         FEATURE_COLS,
        "feature_label":   _LABELS,
        "perm_importance": imp_mean,
        "perm_std":        imp_std,
    }).sort_values("perm_importance", ascending=False).reset_index(drop=True)


# ── Method 4: Error analysis ──────────────────────────────────────────────────

def run_error_analysis(pipelines: dict, X_test, y_test) -> pd.DataFrame:
    """Find patients misclassified by ALL models simultaneously.

    Hard cases are instances where every model is wrong.  They reveal
    inherent ambiguity in the feature space — often borderline cases where
    glucose and BMI are in the normal range but diabetes is still present
    (or vice versa).

    Outputs
    -------
    D9_error_analysis.csv  : feature values + true label + each model's pred
    D9_error_profile.png   : radar/bar chart comparing hard vs easy profiles
    """
    print("\n=== Error analysis ===")
    preds = {}
    for name, pipe in pipelines.items():
        preds[name] = pipe.predict(X_test)

    pred_df = pd.DataFrame(preds)
    correct = pred_df.apply(lambda row: (row == y_test.values).all(), axis=1)
    # Hard = misclassified by ALL
    hard_mask = pred_df.apply(lambda row: (row != y_test.values).all(), axis=1)

    n_hard = hard_mask.sum()
    n_total = len(X_test)
    print(f"  Hard cases (all models wrong): {n_hard} / {n_total} "
          f"({100 * n_hard / n_total:.1f} %)")

    # Build detailed CSV
    result_df = X_test.copy().reset_index(drop=True)
    result_df["true_label"] = y_test.values
    for name, p in preds.items():
        result_df[f"pred_{name}"] = p
    result_df["all_wrong"] = hard_mask.values
    result_df["n_models_wrong"] = (pred_df != y_test.values[:, None]).sum(axis=1).values

    out_csv = RESULTS_DIR / "D9_error_analysis.csv"
    result_df.to_csv(out_csv, index=False)
    print(f"  Saved: {out_csv}")

    # Profile plot: hard vs easy cases — mean feature values
    hard_rows = result_df[result_df["all_wrong"]][FEATURE_COLS]
    easy_rows = result_df[~result_df["all_wrong"]][FEATURE_COLS]

    if len(hard_rows) == 0:
        print("  No hard cases — skipping profile plot.")
        return result_df

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(FEATURE_COLS))
    width = 0.35

    # Normalise by the overall mean+std for comparability across features
    overall_mean = result_df[FEATURE_COLS].mean()
    overall_std  = result_df[FEATURE_COLS].std().replace(0, 1)

    hard_z = ((hard_rows.mean() - overall_mean) / overall_std).values
    easy_z = ((easy_rows.mean() - overall_mean) / overall_std).values

    ax.bar(x - width / 2, hard_z, width, label="Hard cases (all wrong)",
           color="#C44E52", edgecolor="white")
    ax.bar(x + width / 2, easy_z, width, label="Easy cases",
           color="#4C72B0", edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(_LABELS, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Z-score (relative to dataset mean)")
    ax.set_title(
        f"D9 — Hard vs Easy Cases Profile\n"
        f"({n_hard} hard cases misclassified by all models)"
    )
    ax.legend()
    fig.tight_layout()
    out_fig = RESULTS_DIR / "D9_error_profile.png"
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_fig}")
    return result_df


# ── Method 5: Per-patient SHAP CSV ───────────────────────────────────────────

def save_shap_per_patient(shap_values: np.ndarray, X_test: pd.DataFrame,
                          pipeline, y_test: pd.Series) -> pd.DataFrame:
    """Export top-2 SHAP features per patient for clinical audit.

    Columns: patient_idx, true_label, pred_label, pred_prob,
             top1_feature, top1_shap, top1_value,
             top2_feature, top2_shap, top2_value
    """
    probs  = pipeline.predict_proba(X_test)[:, 1]
    preds  = (probs >= 0.5).astype(int)
    rows = []
    for i in range(len(X_test)):
        sv = shap_values[i]
        order = np.argsort(np.abs(sv))[::-1]
        top1 = order[0]
        top2 = order[1] if len(order) > 1 else order[0]
        rows.append({
            "patient_idx":   i,
            "true_label":    int(y_test.iloc[i]),
            "pred_label":    int(preds[i]),
            "pred_prob":     round(float(probs[i]), 4),
            "top1_feature":  _LABELS[top1],
            "top1_shap":     round(float(sv[top1]), 5),
            "top1_value":    round(float(X_test.iloc[i, top1]), 4),
            "top2_feature":  _LABELS[top2],
            "top2_shap":     round(float(sv[top2]), 5),
            "top2_value":    round(float(X_test.iloc[i, top2]), 4),
            "correct":       int(preds[i] == y_test.iloc[i]),
        })
    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "D9_shap_per_patient.csv"
    df.to_csv(out, index=False)
    print(f"    Saved: {out} ({len(df)} patients)")
    return df


# ── XAI summary CSV (ANN) ────────────────────────────────────────────────────

def save_xai_summary(shap_values, perm_df) -> pd.DataFrame:
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({
        "feature":       FEATURE_COLS,
        "feature_label": _LABELS,
        "mean_abs_shap": mean_abs_shap,
    })
    summary = shap_df.merge(
        perm_df[["feature", "perm_importance", "perm_std"]], on="feature", how="left",
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True).round(5)

    out = RESULTS_DIR / "D9_xai_summary.csv"
    summary.to_csv(out, index=False)
    print(f"    Saved: {out}")
    print("\n── XAI summary (ANN) ──")
    print(summary[["feature_label", "mean_abs_shap", "perm_importance"]].to_string(index=False))
    return summary


# ── Main entry point ──────────────────────────────────────────────────────────

def run_xai() -> dict:
    """Full XAI pipeline. Returns a dict consumed by _report_writer."""
    print("\n=== XAI Analysis — D9 ===")

    print("  Loading dataset…")
    X, y = load_dataset("D9")

    # Fixed 80/20 split (same seed as threshold/calibration analyses)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(sss.split(X, y))
    X_train = X.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    X_test  = X.iloc[test_idx].reset_index(drop=True)
    y_test  = y.iloc[test_idx].reset_index(drop=True)
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    # ── 1. Fit ANN ────────────────────────────────────────────────────────────
    print("  Training ANN (MLP)…")
    ann_pipe = _fit_model("ANN (MLP)", X_train, y_train)
    test_acc = (ann_pipe.predict(X_test) == y_test).mean()
    print(f"  ANN test accuracy: {test_acc:.4f}")

    # ── 2. SHAP KernelExplainer (ANN) ────────────────────────────────────────
    print("  SHAP KernelExplainer (ANN)…")
    shap_values, explainer = _run_shap_kernel(ann_pipe, X_train, X_test)
    base_value = float(explainer.expected_value)
    print(f"  Base value: {base_value:.4f}")

    # Keep original summary/bar names for backward compatibility
    try:
        import shap as _shap
        _shap.summary_plot(shap_values, X_test.values, feature_names=_LABELS,
                           show=False, plot_type="dot")
        plt.title("SHAP Summary — ANN (MLP) on D9 (Pima Diabetes)", fontsize=12, pad=10)
        plt.tight_layout()
        out = RESULTS_DIR / "D9_xai_shap_summary.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close("all")
        print(f"    Saved: {out}")
    except Exception:
        pass

    ann_mean_abs = plot_shap_bar(shap_values, suffix="ann",
                                  title="SHAP Feature Importance — ANN (MLP) on D9")
    waterfall_result = plot_shap_waterfall(shap_values, X_test, ann_pipe, base_value)

    # ── 3. SHAP TreeExplainer (CatBoost, XGBoost) ────────────────────────────
    shap_dict: dict[str, np.ndarray] = {"ANN (MLP)": ann_mean_abs}

    for booster_name in ["CatBoost", "XGBoost"]:
        print(f"  Fitting {booster_name} for TreeExplainer…")
        booster_pipe = _fit_model(booster_name, X_train, y_train)
        ma = run_tree_shap(booster_name, X_train, y_train, X_test)
        if ma is not None:
            shap_dict[booster_name] = ma

    print("  Cross-model SHAP comparison…")
    plot_tree_shap_comparison(shap_dict)

    # ── 4. Permutation Importance (ANN) ──────────────────────────────────────
    print("  Permutation importance (ANN)…")
    perm_df = run_permutation_importance(ann_pipe, X_test, y_test)

    # ── 5. XAI summary CSV ───────────────────────────────────────────────────
    xai_summary = save_xai_summary(shap_values, perm_df)

    # ── 6. Per-patient SHAP CSV ───────────────────────────────────────────────
    print("  Per-patient SHAP CSV…")
    per_patient_df = save_shap_per_patient(shap_values, X_test, ann_pipe, y_test)

    # ── 7. Error analysis (all available models) ─────────────────────────────
    print("  Fitting all models for error analysis…")
    models_to_check = ["ANN (MLP)", "CatBoost", "XGBoost", "LightGBM"]
    fitted_pipes = {}
    for name in models_to_check:
        try:
            fitted_pipes[name] = _fit_model(name, X_train, y_train)
        except Exception as exc:
            print(f"    [WARN] {name} failed: {exc}")
    error_df = run_error_analysis(fitted_pipes, X_test, y_test)

    # ── Collect return values ──────────────────────────────────────────────
    top3_shap = xai_summary.head(3)["feature_label"].tolist()
    top3_perm = perm_df.head(3)["feature_label"].tolist()

    if waterfall_result and waterfall_result[0] is not None:
        wf_idx, wf_prob, wf_sample = waterfall_result
    else:
        wf_idx, wf_prob, wf_sample = None, None, None

    n_hard = int(error_df["all_wrong"].sum()) if "all_wrong" in error_df.columns else 0

    print("\n  XAI analysis complete.")
    return {
        "test_accuracy":    test_acc,
        "base_value":       base_value,
        "shap_values":      shap_values,
        "perm_df":          perm_df,
        "xai_summary":      xai_summary,
        "top3_shap":        top3_shap,
        "top3_perm":        top3_perm,
        "waterfall_idx":    wf_idx,
        "waterfall_prob":   wf_prob,
        "waterfall_sample": wf_sample,
        "X_test":           X_test,
        "y_test":           y_test,
        "per_patient_df":   per_patient_df,
        "error_df":         error_df,
        "n_hard_cases":     n_hard,
        "shap_dict":        shap_dict,
    }


if __name__ == "__main__":
    run_xai()
