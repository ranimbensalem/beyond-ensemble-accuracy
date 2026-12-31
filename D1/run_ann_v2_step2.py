"""Step 2: Nested inner-CV ablation runner for ANN v2 on D1.

Rules:
- One modification at a time vs the exact same Base ANN, on the same 15 outer folds & seeds.
- Evaluates strictly on inner CV (StratifiedKFold(3)) of each outer fold's training set.
  Outer test folds are NEVER touched.
- Decision rule (fixed): retain a variant iff mean inner log-loss decreases AND
  inner log-loss improves in >= 10 of the 15 outer folds.
"""
from __future__ import annotations

import argparse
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
from src.ann import SEED, make_enhanced_pipeline, set_all_seeds
from src.ann_v2 import TabularANNv2Classifier, make_v2_pipeline
from src.tuning import get_outer_splits

# Continuous feature indices in D1: age(0), resting bp s(3), cholesterol(4), max heart rate(7), oldpeak(9)
NUM_INDICES = (0, 3, 4, 7, 9)
# Categorical feature indices in D1: chest pain type(2), resting ecg(6), ST slope(10)
CAT_INDICES = (2, 6, 10)
# Fixed seed list for variant e (e1 = first 10, e2 = all 20)
SEEDS_20 = [SEED + i * 101 for i in range(20)]
SEEDS_10 = SEEDS_20[:10]


def _build_variant(variant_key: str):
    base_kwargs = dict(
        num_indices=NUM_INDICES,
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
        random_state=SEED,
    )
    if variant_key == "base":
        return "Base ANN (64-32 SiLU)", TabularANNv2Classifier(num_emb_type="none", **base_kwargs), ()
    if variant_key == "b_ple":
        return "b1: + NumEmb (PLE-16, d=8)", TabularANNv2Classifier(
            num_emb_type="ple", ple_bins=16, d_num_emb=8, **base_kwargs
        ), ()
    if variant_key == "b_periodic":
        return "b2: + NumEmb (Periodic-8, d=8)", TabularANNv2Classifier(
            num_emb_type="periodic", periodic_freqs=8, periodic_sigma=0.1, d_num_emb=8, **base_kwargs
        ), ()
    if variant_key == "a_cat_emb":
        return "a: + CatEmb (d=4, train-only vocab)", TabularANNv2Classifier(
            num_emb_type="none", cat_indices=CAT_INDICES, d_cat_emb=4, **base_kwargs
        ), CAT_INDICES
    if variant_key == "d1_ls":
        return "d1: + Label Smoothing (0.05)", TabularANNv2Classifier(
            num_emb_type="none", label_smoothing=0.05, **base_kwargs
        ), ()
    if variant_key == "d2_swa":
        return "d2: + Weight Averaging (SWA, start=15)", TabularANNv2Classifier(
            num_emb_type="none", use_swa=True, swa_start=15, **base_kwargs
        ), ()
    if variant_key == "c1_resnet":
        return "c1: ResNet (d=64, 2 blocks)", TabularANNv2Classifier(
            num_emb_type="none", arch_type="resnet", resnet_d_block=64, resnet_n_blocks=2, **base_kwargs
        ), ()
    if variant_key == "c2_tabm":
        return "c2: TabM (k=8, 64-32)", TabularANNv2Classifier(
            num_emb_type="none", arch_type="tabm", tabm_k=8, **base_kwargs
        ), ()
    raise ValueError(f"Unknown variant_key: {variant_key}")


def _eval_inner_cv_for_variant(
    X: pd.DataFrame,
    y: pd.Series,
    variant_key: str,
    cache_dir: Path,
    inner_splits: int = 3,
) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    splits = get_outer_splits(X, y)
    display_name, _, _ = _build_variant(variant_key)
    rows = []

    for k, (tr, _) in enumerate(splits):
        fpath = cache_dir / f"{variant_key}_outer{k:02d}.json"
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                rows.append(json.load(f))
            continue

        X_tr_outer = X.iloc[tr].reset_index(drop=True)
        y_tr_outer = y.iloc[tr].reset_index(drop=True)

        skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=SEED)
        oof_prob = np.zeros(len(X_tr_outer), dtype=float)
        n_params = 0
        t0 = time.time()
        for in_tr, in_val in skf.split(X_tr_outer, y_tr_outer):
            set_all_seeds(SEED)
            _, est, cat_idx = _build_variant(variant_key)
            if cat_idx:
                pipe = make_v2_pipeline(est, cat_indices=cat_idx, treat_chol_zero=True, add_missing_indicator=True)
            else:
                pipe = make_enhanced_pipeline(est, treat_chol_zero=True, add_missing_indicator=True, scale=True)
            pipe.fit(X_tr_outer.iloc[in_tr], y_tr_outer.iloc[in_tr])
            n_params = pipe.named_steps["model"].n_params_
            oof_prob[in_val] = pipe.predict_proba(X_tr_outer.iloc[in_val])[:, 1]
        dt = time.time() - t0

        y_true = y_tr_outer.to_numpy()
        y_pred = (oof_prob >= 0.5).astype(int)
        row = {
            "variant": variant_key,
            "display_name": display_name,
            "outer_fold": k,
            "n_params": int(n_params),
            "inner_log_loss": float(log_loss(y_true, oof_prob)),
            "inner_accuracy": float(accuracy_score(y_true, y_pred)),
            "inner_roc_auc": float(roc_auc_score(y_true, oof_prob)),
            "compute_time_s": float(dt),
        }
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(row, f)
        rows.append(row)

    return pd.DataFrame(rows)


def _eval_inner_cv_seed_ensembles(
    X: pd.DataFrame,
    y: pd.Series,
    cache_dir: Path,
    inner_splits: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate e1 (10 seeds) and e2 (20 seeds) on Base ANN with probability averaging."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    splits = get_outer_splits(X, y)
    rows_e1, rows_e2 = [], []

    for k, (tr, _) in enumerate(splits):
        fpath = cache_dir / f"e_seeds_outer{k:02d}.json"
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                cached = json.load(f)
            rows_e1.append(cached["e1"])
            rows_e2.append(cached["e2"])
            continue

        X_tr_outer = X.iloc[tr].reset_index(drop=True)
        y_tr_outer = y.iloc[tr].reset_index(drop=True)

        skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=SEED)
        oof_probs_20 = np.zeros((len(SEEDS_20), len(X_tr_outer)), dtype=float)
        time_10 = 0.0
        time_20 = 0.0

        for in_tr, in_val in skf.split(X_tr_outer, y_tr_outer):
            X_in_tr, y_in_tr = X_tr_outer.iloc[in_tr], y_tr_outer.iloc[in_tr]
            X_in_val = X_tr_outer.iloc[in_val]
            for s_idx, s in enumerate(SEEDS_20):
                t0 = time.time()
                set_all_seeds(s)
                _, est, _ = _build_variant("base")
                est.set_params(random_state=s)
                pipe = make_enhanced_pipeline(est, treat_chol_zero=True, add_missing_indicator=True, scale=True)
                pipe.fit(X_in_tr, y_in_tr)
                oof_probs_20[s_idx, in_val] = pipe.predict_proba(X_in_val)[:, 1]
                dt_s = time.time() - t0
                time_20 += dt_s
                if s_idx < 10:
                    time_10 += dt_s

        y_true = y_tr_outer.to_numpy()
        p10 = oof_probs_20[:10].mean(axis=0)
        p20 = oof_probs_20[:20].mean(axis=0)

        r1 = {
            "variant": "e1_10seeds",
            "display_name": "e1: Base ANN (10-Seed Ensemble)",
            "outer_fold": k,
            "n_params": 3137,
            "inner_log_loss": float(log_loss(y_true, p10)),
            "inner_accuracy": float(accuracy_score(y_true, (p10 >= 0.5).astype(int))),
            "inner_roc_auc": float(roc_auc_score(y_true, p10)),
            "compute_time_s": float(time_10),
        }
        r2 = {
            "variant": "e2_20seeds",
            "display_name": "e2: Base ANN (20-Seed Ensemble)",
            "outer_fold": k,
            "n_params": 3137,
            "inner_log_loss": float(log_loss(y_true, p20)),
            "inner_accuracy": float(accuracy_score(y_true, (p20 >= 0.5).astype(int))),
            "inner_roc_auc": float(roc_auc_score(y_true, p20)),
            "compute_time_s": float(time_20),
        }
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump({"e1": r1, "e2": r2}, f)
        rows_e1.append(r1)
        rows_e2.append(r2)

    return pd.DataFrame(rows_e1), pd.DataFrame(rows_e2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, required=True, choices=["b", "a", "d", "c", "e"])
    args = parser.parse_args()

    out_dir = ROOT / "results" / "D1_ann_v2"
    cache_dir = out_dir / "cache_step2"
    X, y = load_dataset("D1", drop_duplicates=True)

    if args.variant == "d":
        # 1. Re-run Base ANN WITHOUT cache and compare per-fold to old base
        print("[Step 2d] Re-running Base ANN WITHOUT cache to verify zero regression...", flush=True)
        fresh_cache = out_dir / "cache_step2_d_freshbase"
        for p in fresh_cache.glob("base_outer*.json"):
            p.unlink()
        df_base_new = _eval_inner_cv_for_variant(X, y, "base", fresh_cache).sort_values("outer_fold")
        df_base_old = _eval_inner_cv_for_variant(X, y, "base", cache_dir).sort_values("outer_fold")
        diff_ll = np.abs(df_base_new["inner_log_loss"].to_numpy() - df_base_old["inner_log_loss"].to_numpy())
        diff_acc = np.abs(df_base_new["inner_accuracy"].to_numpy() - df_base_old["inner_accuracy"].to_numpy())
        diff_auc = np.abs(df_base_new["inner_roc_auc"].to_numpy() - df_base_old["inner_roc_auc"].to_numpy())
        max_diff = float(max(diff_ll.max(), diff_acc.max(), diff_auc.max()))
        check_df = pd.DataFrame({
            "outer_fold": df_base_new["outer_fold"].to_numpy(),
            "abs_diff_log_loss": diff_ll,
            "abs_diff_accuracy": diff_acc,
            "abs_diff_roc_auc": diff_auc,
        })
        check_df.to_csv(out_dir / "step2_d_base_check.csv", index=False)
        print(f"[Step 2d] Max difference vs old Base ANN = {max_diff:.2e}", flush=True)
        if max_diff > 1e-12:
            raise RuntimeError(f"Base ANN changed! max_diff={max_diff}")
        df_base = df_base_new
        eval_cache = out_dir / "cache_step2_d"
        keys = ["d1_ls", "d2_swa"]
    elif args.variant == "c":
        print("[Step 2c] Loading Base ANN (with n_params) and evaluating c1_resnet, c2_tabm...", flush=True)
        # Compute Base ANN n_params once via architecture instantiation
        df_base = _eval_inner_cv_for_variant(X, y, "base", cache_dir)
        if "n_params" not in df_base.columns:
            from src.ann_v2 import TabularANNv2Net
            tmp_net = TabularANNv2Net(
                n_total_features=12, num_indices=list(NUM_INDICES),
                other_indices=[i for i in range(12) if i not in NUM_INDICES],
                num_emb_type="none", hidden_dims=(64, 32), activation="silu",
                dropout=0.2, use_batch_norm=True,
            )
            df_base["n_params"] = int(sum(p.numel() for p in tmp_net.parameters() if p.requires_grad))
        eval_cache = out_dir / "cache_step2_c"
        keys = ["c1_resnet", "c2_tabm"]
    else:
        print("[Step 2] Evaluating Base ANN (inner CV across 15 outer folds)...", flush=True)
        df_base = _eval_inner_cv_for_variant(X, y, "base", cache_dir)
        eval_cache = cache_dir
        if args.variant == "b":
            keys = ["b_ple", "b_periodic"]
        elif args.variant == "a":
            keys = ["a_cat_emb"]
        else:
            keys = []

    if args.variant == "e":
        print(f"[Step 2e] Seeds_10={SEEDS_10}", flush=True)
        print(f"[Step 2e] Seeds_20={SEEDS_20}", flush=True)
        df_base = _eval_inner_cv_for_variant(X, y, "base", cache_dir)
        df_base["n_params"] = 3137
        df_e1, df_e2 = _eval_inner_cv_seed_ensembles(X, y, out_dir / "cache_step2_e")
        all_dfs = [df_base, df_e1, df_e2]
    else:
        all_dfs = [df_base]
        for vk in keys:
            print(f"[Step 2] Evaluating {vk} (inner CV across 15 outer folds)...", flush=True)
            all_dfs.append(_eval_inner_cv_for_variant(X, y, vk, eval_cache))

    folds_df = pd.concat(all_dfs, ignore_index=True)
    folds_df.to_csv(out_dir / f"step2_{args.variant}_inner_folds.csv", index=False)

    # Compute summary & paired comparison vs base
    base_ll = df_base.sort_values("outer_fold")["inner_log_loss"].to_numpy()
    base_acc = df_base.sort_values("outer_fold")["inner_accuracy"].to_numpy()
    base_auc = df_base.sort_values("outer_fold")["inner_roc_auc"].to_numpy()

    summary_rows = []
    for vk, g in folds_df.groupby("variant", sort=False):
        gs = g.sort_values("outer_fold")
        ll = gs["inner_log_loss"].to_numpy()
        acc = gs["inner_accuracy"].to_numpy()
        auc = gs["inner_roc_auc"].to_numpy()
        wins_ll = int(np.sum(ll < base_ll)) if vk != "base" else 0
        retain = bool((vk != "base") and (ll.mean() < base_ll.mean()) and (wins_ll >= 10))
        summary_rows.append(
            {
                "variant": vk,
                "display_name": gs["display_name"].iloc[0],
                "n_params": int(gs["n_params"].iloc[0]) if "n_params" in gs.columns else None,
                "inner_log_loss_mean": float(ll.mean()),
                "inner_log_loss_std": float(ll.std(ddof=1)),
                "delta_log_loss_vs_base": float(ll.mean() - base_ll.mean()),
                "ll_wins_over_base_15": wins_ll if vk != "base" else None,
                "inner_acc_mean": float(acc.mean()),
                "inner_acc_std": float(acc.std(ddof=1)),
                "delta_acc_vs_base": float(acc.mean() - base_acc.mean()),
                "inner_auc_mean": float(auc.mean()),
                "inner_auc_std": float(auc.std(ddof=1)),
                "delta_auc_vs_base": float(auc.mean() - base_auc.mean()),
                "total_time_s": float(gs["compute_time_s"].sum()),
                "retain_rule_met": retain if vk != "base" else None,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / f"step2_{args.variant}_summary.csv", index=False)
    print(f"\n=== Step 2 ({args.variant}) Inner-CV Summary ===")
    print(summary_df.to_string(index=False))

    if args.variant == "e":
        e1s = df_e1.sort_values("outer_fold")
        e2s = df_e2.sort_values("outer_fold")
        ll1, ll2 = e1s["inner_log_loss"].to_numpy(), e2s["inner_log_loss"].to_numpy()
        acc1, acc2 = e1s["inner_accuracy"].to_numpy(), e2s["inner_accuracy"].to_numpy()
        auc1, auc2 = e1s["inner_roc_auc"].to_numpy(), e2s["inner_roc_auc"].to_numpy()
        wins_e2_vs_e1 = int(np.sum(ll2 < ll1))
        keep_e2 = bool((ll2.mean() < ll1.mean()) and (wins_e2_vs_e1 >= 10))
        comp_df = pd.DataFrame([{
            "comparison": "e2_20seeds vs e1_10seeds",
            "delta_log_loss": float(ll2.mean() - ll1.mean()),
            "ll_wins_e2_over_e1_15": wins_e2_vs_e1,
            "delta_accuracy": float(acc2.mean() - acc1.mean()),
            "delta_roc_auc": float(auc2.mean() - auc1.mean()),
            "extra_time_s": float(e2s["compute_time_s"].sum() - e1s["compute_time_s"].sum()),
            "keep_e2": keep_e2,
            "selected_seed_variant": "e2_20seeds" if keep_e2 else "e1_10seeds",
        }])
        comp_df.to_csv(out_dir / "step2_e_e2_vs_e1.csv", index=False)
        print("\n=== e2 vs e1 Comparison ===")
        print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
