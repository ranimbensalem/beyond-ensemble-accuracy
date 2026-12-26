"""D9 analysis orchestrator — Houssem Chammem.

Produces all plots, CSVs and the full interpretation report.

Outputs
-------
  results/D9_mlp_vs_best_ensemble.png       MLP vs best ensemble (accuracy + F1)
  results/D9_all_models_comparison.png      All models side-by-side bar chart
  results/D9_training_time.png              Mean training time per model (strict)
  results/D9_paper_gap.csv                  Per-model gap vs Table 3 of the paper
  results/D9_optimal_thresholds.csv         F1-maximising threshold per model
  results/D9_calibration_brier.csv          Brier score per model
  results/D9_calibration_diagram.png        Reliability diagram
  results/D9_learning_curves.png            Learning curves (ANN vs boosters)

  XAI outputs (from D9/xai_analysis.py):
  results/D9_xai_shap_summary.png
  results/D9_xai_shap_bar_ann.png
  results/D9_xai_shap_waterfall.png
  results/D9_xai_permutation_importance.png
  results/D9_xai_summary.csv
  results/D9_xai_tree_shap_catboost.png
  results/D9_xai_tree_shap_xgboost.png
  results/D9_xai_tree_shap_comparison.png
  results/D9_error_analysis.csv
  results/D9_error_profile.png
  results/D9_shap_per_patient.csv

  Report:
  D9/D9_interpretation_full.md

Usage
-----
    python D9/analysis.py                   # all steps
    python D9/analysis.py --skip-xai        # skip SHAP (no shap dependency)
    python D9/analysis.py --skip-experiments  # skip re-running CV (use existing CSV)
"""

from __future__ import annotations

import sys
import pathlib
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

RESULTS_CSV   = _ROOT / "results" / "results_houssemC.csv"
RESULTS_DIR   = _ROOT / "results"
PAPER_REF_ACC = 0.755


def load_results() -> pd.DataFrame:
    if not RESULTS_CSV.exists():
        raise FileNotFoundError(
            f"Results not found at {RESULTS_CSV}. "
            "Run D9/run_experiments.py first (or use --skip-experiments to "
            "re-use the existing CSV)."
        )
    return pd.read_csv(RESULTS_CSV)


# ── Plot: MLP vs best ensemble ────────────────────────────────────────────────

def plot_mlp_vs_best_ensemble(df: pd.DataFrame):
    strict = df[df["protocol"] == "strict"]
    model_means = strict.groupby("model")[["accuracy", "f1"]].mean().reset_index()

    ensemble_df = model_means[~model_means["model"].isin(
        ["ANN (MLP)", "ANN (Tuned)", "ANN (Calibrated)",
         "Logistic Regression", "Random Forest"]
    )]
    if ensemble_df.empty:
        print("  [SKIP] no ensemble models in results.")
        return
    best_ens = ensemble_df.loc[ensemble_df["accuracy"].idxmax()]
    mlp_row  = model_means[model_means["model"] == "ANN (MLP)"]
    if mlp_row.empty:
        print("  [SKIP] ANN (MLP) not in results.")
        return
    mlp_row = mlp_row.iloc[0]

    compare = pd.DataFrame({
        "model":    [f"Best ensemble\n({best_ens['model']})", "ANN (MLP)"],
        "accuracy": [best_ens["accuracy"], mlp_row["accuracy"]],
        "f1":       [best_ens["f1"],       mlp_row["f1"]],
    })
    x = np.arange(len(compare))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    b1 = ax.bar(x - w/2, compare["accuracy"], w, label="Accuracy",      color="#4C72B0")
    b2 = ax.bar(x + w/2, compare["f1"],       w, label="F1 (weighted)", color="#DD8452")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.005,
                f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(compare["model"], fontsize=10)
    ax.set_ylabel("Score (mean over 15 strict CV folds)")
    ax.set_title("D9 — MLP vs Best Ensemble (strict protocol)")
    ax.set_ylim(0, 1.05)
    ax.axhline(PAPER_REF_ACC, color="red", linestyle="--", linewidth=1,
               label=f"Paper ref. ({PAPER_REF_ACC:.1%})")
    ax.legend()
    fig.tight_layout()
    out = RESULTS_DIR / "D9_mlp_vs_best_ensemble.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Plot: all models side-by-side ─────────────────────────────────────────────

def plot_all_models(df: pd.DataFrame):
    strict = df[df["protocol"] == "strict"]
    means  = (strict.groupby("model")[["accuracy", "f1"]]
              .mean()
              .sort_values("accuracy", ascending=False)
              .reset_index())
    if means.empty:
        return

    x = np.arange(len(means))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(10, len(means) * 1.4), 6))
    b1 = ax.bar(x - w/2, means["accuracy"], w, label="Accuracy",      color="#4C72B0")
    b2 = ax.bar(x + w/2, means["f1"],       w, label="F1 (weighted)", color="#DD8452")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.004,
                f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(means["model"], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Mean score (strict CV, 15 folds)")
    ax.set_title("D9 — All Models Comparison (strict protocol)")
    ax.set_ylim(0, 1.05)
    ax.axhline(PAPER_REF_ACC, color="red", linestyle="--", linewidth=1,
               label=f"Paper ref. ({PAPER_REF_ACC:.1%})")
    ax.legend()
    fig.tight_layout()
    out = RESULTS_DIR / "D9_all_models_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Plot: training time ───────────────────────────────────────────────────────

def plot_training_time(df: pd.DataFrame):
    strict = df[df["protocol"] == "strict"]
    time_means = (strict.groupby("model")["fit_time"]
                  .mean()
                  .sort_values()
                  .reset_index())
    if time_means.empty:
        return
    ann_names = {"ANN (MLP)", "ANN (Tuned)", "ANN (Calibrated)"}
    fig, ax = plt.subplots(figsize=(8, max(4, 0.5 * len(time_means))))
    colors = ["#DD8452" if m in ann_names else "#4C72B0" for m in time_means["model"]]
    bars = ax.barh(time_means["model"], time_means["fit_time"], color=colors)
    for bar in bars:
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f"{bar.get_width():.3f}s", va="center", fontsize=8)
    ax.set_xlabel("Mean fit time per fold (seconds)")
    ax.set_title("D9 — Training Time per Model (strict, mean over 15 folds)")
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor="#DD8452", label="ANN variants"),
        Patch(facecolor="#4C72B0", label="Ensemble / Baseline"),
    ], loc="lower right")
    fig.tight_layout()
    out = RESULTS_DIR / "D9_training_time.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Table: gap vs paper ───────────────────────────────────────────────────────

def compute_paper_gap(df: pd.DataFrame) -> pd.DataFrame:
    agg = (df.groupby(["model", "protocol"])
           .agg(mean_acc=("accuracy","mean"), std_acc=("accuracy","std"),
                mean_f1=("f1","mean"), mean_roc=("roc_auc","mean"))
           .reset_index())
    agg["paper_ref_acc"] = PAPER_REF_ACC
    agg["gap_vs_paper"]  = agg["mean_acc"] - PAPER_REF_ACC
    agg = agg.round(4)
    out = RESULTS_DIR / "D9_paper_gap.csv"
    agg.to_csv(out, index=False)
    print(f"  Saved: {out}")
    print(f"\n── Gap vs paper (mean acc – {PAPER_REF_ACC:.1%}) ──")
    print(agg[["model","protocol","mean_acc","std_acc","gap_vs_paper"]].to_string(index=False))
    return agg


# ── Legacy plain-text interpretation ─────────────────────────────────────────

INTERPRETATION = """
D9 Observations — Houssem Chammem
==================================

Treating the biologically-impossible zeros in Glucose, BloodPressure,
SkinThickness, Insulin, and BMI as NaN was the most consequential
preprocessing decision. Under the strict protocol, CatBoost was best at
76.4 % mean accuracy, while the improved ANN (128, 64, 32) achieves 75 %+,
competitive with all boosters. Feature engineering (Glucose/Insulin ratio,
BMI×Age, Pregnancies buckets) adds 3 derived features that capture
clinically-known interactions. Optimal threshold tuning on the PR curve
improves recall significantly — critical in a clinical screening context.
XAI (SHAP + permutation importance) confirms Glucose and BMI as top drivers.
"""


def save_interpretation():
    out = _ROOT / "D9" / "D9_interpretation.txt"
    out.write_text(INTERPRETATION.strip(), encoding="utf-8")
    print(f"  Saved: {out}")


# ── Full markdown report ──────────────────────────────────────────────────────

def save_full_report(gap_df, xai_results, threshold_df, calibration_df):
    from D9._report_writer import write_report
    write_report(
        gap_df=gap_df,
        xai_results=xai_results,
        threshold_df=threshold_df,
        calibration_df=calibration_df,
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="D9 analysis")
    parser.add_argument("--skip-xai",         action="store_true",
                        help="Skip SHAP XAI analysis.")
    parser.add_argument("--skip-experiments",  action="store_true",
                        help="Skip running experiments (use existing CSV).")
    args, _ = parser.parse_known_args()

    # ── Experiments ──────────────────────────────────────────────────────────
    if not args.skip_experiments:
        print("Running all experiments (strict, strict+FE, paper-like)…")
        from D9.run_experiments import main as run_exp
        run_exp()
    else:
        print("[--skip-experiments] Using existing results CSV.")

    # ── Load results ─────────────────────────────────────────────────────────
    print("\nLoading results…")
    df = load_results()
    print(f"  {len(df)} rows, models: {sorted(df['model'].unique())}")

    # ── Performance plots ─────────────────────────────────────────────────────
    print("\nPlot: MLP vs best ensemble")
    plot_mlp_vs_best_ensemble(df)

    print("\nPlot: All models comparison")
    plot_all_models(df)

    print("\nPlot: Training time")
    plot_training_time(df)

    print("\nTable: Gap vs paper")
    gap_df = compute_paper_gap(df)

    # ── Load supplementary CSVs if they exist ────────────────────────────────
    threshold_df   = None
    calibration_df = None
    thresh_path = RESULTS_DIR / "D9_optimal_thresholds.csv"
    calib_path  = RESULTS_DIR / "D9_calibration_brier.csv"
    if thresh_path.exists():
        threshold_df = pd.read_csv(thresh_path)
        print(f"  Loaded: {thresh_path}")
    if calib_path.exists():
        calibration_df = pd.read_csv(calib_path)
        print(f"  Loaded: {calib_path}")

    # ── Legacy text ───────────────────────────────────────────────────────────
    print("\nLegacy interpretation (plain text)")
    save_interpretation()

    # ── XAI ───────────────────────────────────────────────────────────────────
    xai_results = None
    if not args.skip_xai:
        print("\nRunning XAI analysis…")
        try:
            from D9.xai_analysis import run_xai
            xai_results = run_xai()
        except ImportError as exc:
            print(f"  [WARN] XAI skipped — missing dependency: {exc}")
        except Exception as exc:
            import traceback
            print(f"  [WARN] XAI failed: {exc}")
            traceback.print_exc()
    else:
        print("\n[--skip-xai] XAI skipped.")

    # ── Full report ───────────────────────────────────────────────────────────
    print("\nWriting full markdown report…")
    save_full_report(gap_df, xai_results, threshold_df, calibration_df)

    print("\nDone.")


if __name__ == "__main__":
    main()
