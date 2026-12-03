"""python -m src.eda -> results/eda_summary.csv + figures/class_balance.png (+ D2/D4 details)"""
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from .data import DATASETS, PAPER_N, load_dataset

rows = []
for d in DATASETS:
    try:
        X, y = load_dataset(d, dedup=False)
    except FileNotFoundError:
        print(f"[skip] {d} (file missing)"); continue
    full = pd.concat([X, y], axis=1)
    dups = int(full.duplicated().sum())
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    rows.append(dict(dataset=d, paper_n=PAPER_N[d], our_n=len(X), duplicates_removed=dups,
                     n_after_dedup=len(X) - dups, missing_cells=int(X.isna().sum().sum()),
                     positives=pos, negatives=neg, minority_ratio=round(min(pos, neg) / len(y), 3)))
    if d in ("D2", "D4"):
        X.describe(include="all").T.to_csv(f"results/eda_{d}_describe.csv")
        print(f"\n--- {d}: missing per column ---\n{X.isna().sum()[X.isna().sum() > 0]}")
    if d == "D4":
        print(f"\nD4: ROC-AUC of 'time' ALONE (no model) = {roc_auc_score(y, -X['time']):.3f}  <- leakage evidence")

df = pd.DataFrame(rows)
df.to_csv("results/eda_summary.csv", index=False)
print("\n", df.to_string(index=False))
ax = df.set_index("dataset")[["positives", "negatives"]].plot.bar(figsize=(8, 4), rot=0)
ax.set_title("Class balance (raw data)"); ax.set_ylabel("rows")
plt.tight_layout(); plt.savefig("figures/class_balance.png", dpi=150)
