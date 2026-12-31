"""Step 3 (Combination part): Sequential inner-CV combination of retained variants (a, d1, e1).

Rules:
- Evaluates strictly on inner CV (StratifiedKFold(3)) of each of the 15 outer folds' training sets.
  Outer test folds are NEVER touched.
- Decision rule: keep an addition iff mean inner log-loss decreases AND improves
  in >= 10 of the 15 outer folds compared to the last retained combination.
  If a + d1 is rejected vs a, test a + e1 vs a.
- Outputs written to results/D1_ann_v2/step3_combo_*.csv.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from D1.load_dataset import load_dataset
from src.ann import SEED, set_all_seeds
from src.ann_v2 import TabularANNv2Classifier, make_v2_pipeline
from src.tuning import get_outer_splits

NUM_INDICES = (0, 3, 4, 7, 9)
CAT_INDICES = (2, 6, 10)
SEEDS_10 = [SEED + i * 101 for i in range(10)]


def _build_combo(label_smoothing: float, seed: int) -> TabularANNv2Classifier:
    return TabularANNv2Classifier(
        num_indices=NUM_INDICES,
        num_emb_type="none",
        cat_indices=CAT_INDICES,
        d_cat_emb=4,
        hidden_dims=(64, 32),
        activation="silu",
        dropout=0.2,
        weight_decay=1e-4,
        use_batch_norm=True,
        optimizer="adamw",
        lr=1e-3,
        lr_schedule="cosine",
        batch_size=32,
        max_epochs=120,
        early_stopping=True,
        val_frac=0.15,
        patience=15,
        label_smoothing=label_smoothing,
        random_state=seed,
    )


def _eval_combo_inner_cv(
    X: pd.DataFrame,
    y: pd.Series,
    combo_key: str,
    display_name: str,
    label_smoothing: float,
    seeds: list[int],
    cache_dir: Path,
    inner_splits: int = 3,
) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    splits = get_outer_splits(X, y)
    rows = []

    for k, (tr, _) in enumerate(splits):
        fpath = cache_dir / f"{combo_key}_outer{k:02d}.json"
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                rows.append(json.load(f))
            continue

        X_tr_outer = X.iloc[tr].reset_index(drop=True)
        y_tr_outer = y.iloc[tr].reset_index(drop=True)
        skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=SEED)
        oof_probs = np.zeros((len(seeds), len(X_tr_outer)), dtype=float)
        t0 = time.time()

        for in_tr, in_val in skf.split(X_tr_outer, y_tr_outer):
            X_in_tr, y_in_tr = X_tr_outer.iloc[in_tr], y_tr_outer.iloc[in_tr]
            X_in_val = X_tr_outer.iloc[in_val]
            for s_idx, s in enumerate(seeds):
                set_all_seeds(s)
                est = _build_combo(label_smoothing=label_smoothing, seed=s)
                pipe = make_v2_pipeline(
                    est, cat_indices=CAT_INDICES, treat_chol_zero=True, add_missing_indicator=True
                )
                pipe.fit(X_in_tr, y_in_tr)
                oof_probs[s_idx, in_val] = pipe.predict_proba(X_in_val)[:, 1]

        dt = time.time() - t0
        p_mean = oof_probs.mean(axis=0)
        y_true = y_tr_outer.to_numpy()
        row = {
            "variant": combo_key,
            "display_name": display_name,
            "outer_fold": k,
            "inner_log_loss": float(log_loss(y_true, p_mean)),
            "inner_accuracy": float(accuracy_score(y_true, (p_mean >= 0.5).astype(int))),
            "inner_roc_auc": float(roc_auc_score(y_true, p_mean)),
            "compute_time_s": float(dt),
        }
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(row, f)
        rows.append(row)

    return pd.DataFrame(rows)


def _compare_vs_ref(df_cand: pd.DataFrame, df_ref: pd.DataFrame, ref_name: str) -> dict:
    gc = df_cand.sort_values("outer_fold")
    gr = df_ref.sort_values("outer_fold")
    ll_c, ll_r = gc["inner_log_loss"].to_numpy(), gr["inner_log_loss"].to_numpy()
    acc_c, acc_r = gc["inner_accuracy"].to_numpy(), gr["inner_accuracy"].to_numpy()
    auc_c, auc_r = gc["inner_roc_auc"].to_numpy(), gr["inner_roc_auc"].to_numpy()
    wins = int(np.sum(ll_c < ll_r))
    retain = bool((ll_c.mean() < ll_r.mean()) and (wins >= 10))
    return {
        "variant": gc["variant"].iloc[0],
        "display_name": gc["display_name"].iloc[0],
        "compared_to": ref_name,
        "inner_log_loss_mean": float(ll_c.mean()),
        "inner_log_loss_std": float(ll_c.std(ddof=1)),
        "delta_log_loss": float(ll_c.mean() - ll_r.mean()),
        "ll_wins_over_ref_15": wins,
        "inner_acc_mean": float(acc_c.mean()),
        "inner_acc_std": float(acc_c.std(ddof=1)),
        "delta_acc": float(acc_c.mean() - acc_r.mean()),
        "inner_auc_mean": float(auc_c.mean()),
        "inner_auc_std": float(auc_c.std(ddof=1)),
        "delta_auc": float(auc_c.mean() - auc_r.mean()),
        "total_time_s": float(gc["compute_time_s"].sum()),
        "retain_rule_met": retain,
    }


def main() -> None:
    out_dir = ROOT / "results" / "D1_ann_v2"
    cache_step2 = out_dir / "cache_step2"
    cache_combo = out_dir / "cache_step3_combo"
    X, y = load_dataset("D1", drop_duplicates=True)

    # 1. Load a (already computed in Step 2 with exact same folds & seed=42)
    print("[Step 3 Combo] Loading a (CatEmb, 1 seed)...", flush=True)
    df_a = _eval_combo_inner_cv(
        X, y, "a_cat_emb", "a: CatEmb (d=4, 1 seed)", label_smoothing=0.0, seeds=[SEED], cache_dir=cache_step2
    )
    a_ll = df_a["inner_log_loss"].to_numpy()
    a_acc = df_a["inner_accuracy"].to_numpy()
    a_auc = df_a["inner_roc_auc"].to_numpy()

    summary_rows = [
        {
            "variant": "a_cat_emb",
            "display_name": "a: CatEmb (d=4, 1 seed)",
            "compared_to": "—",
            "inner_log_loss_mean": float(a_ll.mean()),
            "inner_log_loss_std": float(a_ll.std(ddof=1)),
            "delta_log_loss": 0.0,
            "ll_wins_over_ref_15": None,
            "inner_acc_mean": float(a_acc.mean()),
            "inner_acc_std": float(a_acc.std(ddof=1)),
            "delta_acc": 0.0,
            "inner_auc_mean": float(a_auc.mean()),
            "inner_auc_std": float(a_auc.std(ddof=1)),
            "delta_auc": 0.0,
            "total_time_s": float(df_a["compute_time_s"].sum()),
            "retain_rule_met": True,
        }
    ]
    all_dfs = [df_a]

    # 2. Evaluate a + d1 vs a
    print("[Step 3 Combo] Evaluating a + d1 (CatEmb + Label Smoothing 0.05)...", flush=True)
    df_ad1 = _eval_combo_inner_cv(
        X,
        y,
        "a_d1",
        "a + d1: CatEmb + LS(0.05)",
        label_smoothing=0.05,
        seeds=[SEED],
        cache_dir=cache_combo,
    )
    all_dfs.append(df_ad1)
    comp_ad1 = _compare_vs_ref(df_ad1, df_a, "a_cat_emb")
    summary_rows.append(comp_ad1)

    if comp_ad1["retain_rule_met"]:
        last_df = df_ad1
        last_name = "a_d1"
        next_key = "a_d1_e1"
        next_disp = "a + d1 + e1: CatEmb + LS(0.05) + 10-Seed"
        next_ls = 0.05
    else:
        last_df = df_a
        last_name = "a_cat_emb"
        next_key = "a_e1"
        next_disp = "a + e1: CatEmb + 10-Seed"
        next_ls = 0.0

    # 3. Evaluate + e1 (10 seeds) vs last retained combination
    print(f"[Step 3 Combo] Evaluating {next_key} vs {last_name}...", flush=True)
    df_next = _eval_combo_inner_cv(
        X,
        y,
        next_key,
        next_disp,
        label_smoothing=next_ls,
        seeds=SEEDS_10,
        cache_dir=cache_combo,
    )
    all_dfs.append(df_next)
    comp_next = _compare_vs_ref(df_next, last_df, last_name)
    summary_rows.append(comp_next)

    folds_df = pd.concat(all_dfs, ignore_index=True)
    folds_df.to_csv(out_dir / "step3_combo_inner_folds.csv", index=False)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "step3_combo_summary.csv", index=False)
    print("\n=== Step 3 Sequential Combination Summary ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
