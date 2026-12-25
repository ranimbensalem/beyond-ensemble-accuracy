"""Stage 0 EDA, summary tables, duplicate-leakage check, and baseline figures for D1."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from D1.load_dataset import DATA_PATH, load_dataset
from src.evaluate import SEED, make_preprocessor
from src.models import get_models


def main():
    out_dir = ROOT / "results" / "D1_extended"
    fig_dir = ROOT / "D1" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ---- EDA
    raw = pd.read_csv(DATA_PATH)
    Xa, ya = load_dataset("D1", drop_duplicates=False)
    Xd, yd = load_dataset("D1", drop_duplicates=True)
    eda = dict(
        rows=len(raw),
        positives=int(ya.sum()),
        negatives=int((1 - ya).sum()),
        missing_cells=int(raw.isna().sum().sum()),
        duplicates=int(raw.duplicated().sum()),
        rows_after_dedup=len(Xd),
        pos_after=int(yd.sum()),
        neg_after=int((1 - yd).sum()),
        minority_ratio_after=round(min(yd.mean(), 1 - yd.mean()), 3),
        zero_cholesterol=int((raw.cholesterol == 0).sum()),
        zero_resting_bp=int((raw["resting bp s"] == 0).sum()),
    )
    print(eda)
    pd.Series(eda).to_csv(out_dir / "eda_D1.csv")

    # ---- Summary
    r = pd.read_csv(ROOT / "results" / "D1.csv")
    s = (
        r[r.protocol == "strict"]
        .groupby(["model", "family"])
        .agg(
            acc=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            prec=("precision", "mean"),
            rec=("recall", "mean"),
            f1=("f1", "mean"),
            auc=("roc_auc", "mean"),
            prauc=("pr_auc", "mean"),
            train_acc=("train_accuracy", "mean"),
            fit_time=("fit_time", "mean"),
        )
        .reset_index()
    )
    p = r[r.protocol == "paperlike"].set_index("model")["accuracy"]
    s["paperlike_acc"] = s.model.map(p)
    s["gap_pts"] = (s.paperlike_acc - s.acc) * 100
    s["overfit_pts"] = (s.train_acc - s.acc) * 100
    s = s.sort_values("acc", ascending=False).reset_index(drop=True)
    s.round(4).to_csv(out_dir / "summary_D1.csv", index=False)
    fmt = s.assign(
        strict=lambda d: (d.acc * 100).round(1).astype(str) + " ± " + (d.acc_std * 100).round(1).astype(str)
    )
    print(fmt[["model", "strict", "paperlike_acc", "gap_pts", "f1", "auc", "train_acc", "fit_time"]].round(3).to_string())
    print("mean gap", s.gap_pts.mean().round(2), "| strict range", s.acc.min().round(3), s.acc.max().round(3))

    # ---- Duplicate-leakage check (strict CV but duplicates kept), 4 fast models
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    models = get_models()
    out = []
    for n in ["Decision Tree", "Random Forest", "LightGBM", "Extra Trees"]:
        pipe = Pipeline([("prep", make_preprocessor()), ("model", clone(models[n][1]))])
        a = cross_val_score(pipe, Xa, ya, cv=cv).mean()
        b = s.set_index("model").loc[n, "acc"]
        out.append((n, round(a, 4), round(b, 4), round((a - b) * 100, 1)))
    dup = pd.DataFrame(out, columns=["model", "strict_with_duplicates", "strict_deduplicated", "dup_effect_pts"])
    print(dup.to_string(index=False))
    dup.to_csv(out_dir / "duplicate_effect_D1.csv", index=False)

    # ---- Figures
    c = {"Bagging": "#1f77b4", "Boosting": "#d62728", "Stacking": "#2ca02c", "ANN": "#9467bd"}
    fig, ax = plt.subplots(figsize=(9, 6))
    d = s.iloc[::-1]
    ax.barh(d.model, d.acc * 100, xerr=d.acc_std * 100, color=[c.get(f, "#888") for f in d.family], capsize=3)
    ax.set_xlim(70, 92)
    ax.set_xlabel("Accuracy (%) – strict protocol, mean ± std over 15 splits")
    ax.set_title("D1 Heart Disease – 16 models")
    plt.tight_layout()
    plt.savefig(fig_dir / "D1_accuracy_strict.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(9, 6))
    y_pos = np.arange(len(d))
    ax.barh(y_pos - 0.2, d.acc * 100, 0.4, label="strict (dedup, CV, scaler in pipeline)", color="#1f77b4")
    ax.barh(y_pos + 0.2, d.paperlike_acc * 100, 0.4, label="paper-like (dups, global scaling, 1 split)", color="#ff7f0e")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(d.model)
    ax.set_xlim(70, 100)
    ax.axvline(96, ls="--", c="k", lw=1)
    ax.text(96.2, 15, "paper best 96%", fontsize=8)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlabel("Accuracy (%)")
    plt.tight_layout()
    plt.savefig(fig_dir / "D1_strict_vs_paperlike.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 5))
    for _, q in s.iterrows():
        ax.scatter(q.fit_time, q.acc * 100, c=c.get(q.family, "#888"), s=50)
        ax.annotate(q.model, (q.fit_time, q.acc * 100), fontsize=6)
    ax.set_xscale("log")
    ax.set_xlabel("Mean fit time (s, log)")
    ax.set_ylabel("Strict accuracy (%)")
    plt.tight_layout()
    plt.savefig(fig_dir / "D1_time_vs_accuracy.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
