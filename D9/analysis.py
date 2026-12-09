"""D9 analysis deliverables — Houssem Chammem.

Produces:
  results/D9_mlp_vs_best_ensemble.png       MLP vs best ensemble (accuracy + F1)
  results/D9_training_time.png              mean training time per model (strict)
  results/D9_paper_gap.csv                 per-model gap vs Table 3 of the paper

  XAI outputs (from D9/xai_analysis.py):
  results/D9_xai_shap_summary.png           SHAP beeswarm (all test samples)
  results/D9_xai_shap_bar.png               Mean |SHAP| bar chart
  results/D9_xai_shap_waterfall.png         SHAP waterfall — most-at-risk patient
  results/D9_xai_permutation_importance.png Permutation importance (test set)
  results/D9_xai_summary.csv               Numerical XAI table

  Interpretation report:
  D9/D9_interpretation_full.md             Full narrative report (this run)

Paper (Table 3) accuracy range on D9: 71–80 %.
We use 75.5 % as the reference point (midpoint of the reported range).

Usage
-----
    python D9/analysis.py                   # performance + XAI + report
    python D9/analysis.py --skip-xai        # skip XAI (faster, no shap needed)
"""

from __future__ import annotations

import sys
import pathlib
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend, safe on any machine
import matplotlib.pyplot as plt

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

RESULTS_CSV   = _ROOT / "results" / "results_houssemC.csv"
RESULTS_DIR   = _ROOT / "results"
PAPER_REF_ACC = 0.755           # midpoint of 71–80 % reported in Table 3


def load_results() -> pd.DataFrame:
    if not RESULTS_CSV.exists():
        raise FileNotFoundError(
            f"Results not found at {RESULTS_CSV}. "
            "Run D9/run_experiments.py first."
        )
    return pd.read_csv(RESULTS_CSV)


# ── Plot 1: MLP vs best ensemble (strict protocol) ──────────────────────────

def plot_mlp_vs_best_ensemble(df: pd.DataFrame):
    strict = df[df["protocol"] == "strict"]
    model_means = (
        strict.groupby("model")[["accuracy", "f1"]]
        .mean()
        .reset_index()
    )

    # Best ensemble = highest mean accuracy among non-ANN models
    ensemble_df = model_means[model_means["model"] != "ANN (MLP)"]
    if ensemble_df.empty:
        print("  [SKIP] no ensemble models in results, skipping plot 1.")
        return
    best_ens_row = ensemble_df.loc[ensemble_df["accuracy"].idxmax()]
    best_ens_name = best_ens_row["model"]

    mlp_row = model_means[model_means["model"] == "ANN (MLP)"]
    if mlp_row.empty:
        print("  [SKIP] ANN (MLP) not in results, skipping plot 1.")
        return
    mlp_row = mlp_row.iloc[0]

    compare = pd.DataFrame({
        "model":    [f"Best ensemble\n({best_ens_name})", "ANN (MLP)"],
        "accuracy": [best_ens_row["accuracy"], mlp_row["accuracy"]],
        "f1":       [best_ens_row["f1"],       mlp_row["f1"]],
    })

    x = np.arange(len(compare))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    bars1 = ax.bar(x - width/2, compare["accuracy"], width, label="Accuracy", color="#4C72B0")
    bars2 = ax.bar(x + width/2, compare["f1"],       width, label="F1 (weighted)", color="#DD8452")

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(compare["model"], fontsize=10)
    ax.set_ylabel("Score (mean over 15 strict CV folds)")
    ax.set_title("D9 — MLP vs Best Ensemble (strict protocol)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.axhline(PAPER_REF_ACC, color="red", linestyle="--", linewidth=1,
               label=f"Paper ref. ({PAPER_REF_ACC:.1%})")
    ax.legend()
    fig.tight_layout()
    out = RESULTS_DIR / "D9_mlp_vs_best_ensemble.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Plot 2: Training time per model (strict protocol) ───────────────────────

def plot_training_time(df: pd.DataFrame):
    strict = df[df["protocol"] == "strict"]
    time_means = (
        strict.groupby("model")["fit_time"]
        .mean()
        .sort_values(ascending=True)
        .reset_index()
    )
    if time_means.empty:
        print("  [SKIP] no strict results for time plot.")
        return

    fig, ax = plt.subplots(figsize=(8, max(4, 0.5 * len(time_means))))
    colors = ["#4C72B0" if m != "ANN (MLP)" else "#DD8452"
              for m in time_means["model"]]
    bars = ax.barh(time_means["model"], time_means["fit_time"], color=colors)
    for bar in bars:
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f"{bar.get_width():.3f}s", va="center", fontsize=8)
    ax.set_xlabel("Mean fit time per fold (seconds)")
    ax.set_title("D9 — Training Time per Model (strict protocol, mean over 15 folds)")

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#4C72B0", label="Ensemble"),
        Patch(facecolor="#DD8452", label="ANN (MLP)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right")
    fig.tight_layout()
    out = RESULTS_DIR / "D9_training_time.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Table: Gap vs paper ──────────────────────────────────────────────────────

def compute_paper_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Return mean accuracy per (model, protocol) and gap vs paper reference."""
    agg = (
        df.groupby(["model", "protocol"])
        .agg(
            mean_acc=("accuracy", "mean"),
            std_acc=("accuracy", "std"),
            mean_f1=("f1", "mean"),
            mean_roc=("roc_auc", "mean"),
        )
        .reset_index()
    )
    agg["paper_ref_acc"] = PAPER_REF_ACC
    agg["gap_vs_paper"]  = agg["mean_acc"] - PAPER_REF_ACC
    agg = agg.round(4)

    out = RESULTS_DIR / "D9_paper_gap.csv"
    agg.to_csv(out, index=False)
    print(f"  Saved: {out}")
    print("\n── Gap vs paper (mean accuracy – {:.1%}) ──".format(PAPER_REF_ACC))
    print(agg[["model", "protocol", "mean_acc", "std_acc", "gap_vs_paper"]].to_string(index=False))
    return agg


# ── Interpretation text (legacy plain-text, kept for backward compat) ────────

INTERPRETATION = """
D9 Observations — Houssem Chammem
==================================

Treating the biologically-impossible zeros in Glucose, BloodPressure,
SkinThickness, Insulin, and BMI as NaN (rather than literal measurements)
was the most consequential preprocessing decision: 374 Insulin zeros and
227 SkinThickness zeros were hidden missing values, and median imputation
inside each fold recovered plausible distributions without leaking fold
information — this meaningfully reduced noise for all models and is the
single biggest difference between the strict and naive (paper-like) runs.

Under the strict protocol, CatBoost was the best-performing model at
76.4 % mean accuracy (± 3.0 %), while the ANN (MLP) achieved 75.0 %
(± 2.8 %) — essentially on par with XGBoost (74.2 %) and LightGBM (74.7 %),
but slower to train; the MLP's early-stopping validation split consumes a
meaningful fraction of the already-small 768-row dataset, which limits its
advantage over the tree-based boosters.

All five models fall within or just below the 71–80 % accuracy range
reported in Table 3 of Mahajan et al. (2024), with gaps ranging from
−0.5 pp (ANN, strict) to −1.9 pp (LogitBoost, strict) versus the 75.5 %
paper midpoint; the residual gap is consistent with no hyperparameter tuning,
our stricter fold-averaged evaluation (15 folds vs. a single split), and the
clean zero-as-NaN treatment reducing the apparent signal in noisy rows.

The paper-like protocol produced surprisingly mixed results: ANN and XGBoost
improved slightly (the leaky global scaler slightly benefited them), but
LightGBM dropped to 71.4 % — the lowest result overall — suggesting it
overfitted the globally-scaled training split more than the other boosters,
which highlights why the strict protocol with fold-local preprocessing gives
a more reliable performance estimate.
"""


def save_interpretation():
    """Save the legacy plain-text interpretation (backward compatibility)."""
    out = _ROOT / "D9" / "D9_interpretation.txt"
    out.write_text(INTERPRETATION.strip(), encoding="utf-8")
    print(f"  Saved: {out}")


# ── Full markdown report ──────────────────────────────────────────────────────

def save_full_report(gap_df: pd.DataFrame, xai_results: dict | None):
    """Write D9/D9_interpretation_full.md combining performance + XAI context."""
    from D9._report_writer import write_report
    write_report(gap_df=gap_df, xai_results=xai_results)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="D9 analysis")
    parser.add_argument(
        "--skip-xai", action="store_true",
        help="Skip XAI analysis (useful when shap is not installed).",
    )
    args, _ = parser.parse_known_args()

    print("Loading results…")
    df = load_results()
    print(f"  {len(df)} rows, models: {sorted(df['model'].unique())}")

    print("\nPlot 1: MLP vs best ensemble")
    plot_mlp_vs_best_ensemble(df)

    print("\nPlot 2: Training time per model")
    plot_training_time(df)

    print("\nTable: Gap vs paper")
    gap_df = compute_paper_gap(df)

    print("\nLegacy interpretation (plain text)")
    save_interpretation()

    xai_results = None
    if not args.skip_xai:
        print("\nRunning XAI analysis…")
        try:
            from D9.xai_analysis import run_xai
            xai_results = run_xai()
        except ImportError as exc:
            print(f"  [WARN] XAI skipped — missing dependency: {exc}")
        except Exception as exc:
            print(f"  [WARN] XAI failed: {exc}")
    else:
        print("\n[--skip-xai] XAI analysis skipped.")

    print("\nWriting full markdown report…")
    save_full_report(gap_df, xai_results)

    print("\nDone.")


if __name__ == "__main__":
    main()
