"""Stage 2 runner: Global & Local XAI, Agreement, Error Analysis, Stability, and V8 Sanity Checks.

Usage:
    python run_xai.py --smoke-test
    python run_xai.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from src.ann import PyTorchTabularClassifier, SeedEnsembleANN, make_enhanced_pipeline, set_all_seeds
from D1.load_dataset import load_dataset
from src.tuning import ARCH_MAP, SEED, build_estimator_from_params, get_outer_splits
from src.xai import (
    compute_perm_importance_fold,
    compute_rank_agreement,
    compute_shap_values_fold,
    explain_lime_instance,
    get_transformed_feature_names,
    plot_beeswarm_panel,
    plot_global_importance,
    plot_local_patient_comparison,
    run_noise_feature_sanity,
)


def _load_fold_params(params_csv: Path) -> dict[str, dict[int, dict]]:
    df = pd.read_csv(params_csv)
    out: dict[str, dict[int, dict]] = {}
    for _, r in df.iterrows():
        key = r["model"]
        out.setdefault(key, {})[int(r["split"])] = json.loads(r["best_params_json"])
    return out


def _pairwise_fold_stability(mat: np.ndarray) -> tuple[float, float]:
    """Mean pairwise Spearman rho and Kendall tau across folds (rows = folds, cols = features)."""
    k = mat.shape[0]
    if k < 2:
        return 1.0, 1.0
    rhos, taus = [], []
    for i in range(k):
        for j in range(i + 1, k):
            rhos.append(float(spearmanr(mat[i], mat[j]).statistic))
            taus.append(float(kendalltau(mat[i], mat[j]).statistic))
    return float(np.mean(rhos)), float(np.mean(taus))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="Run on 2 folds only")
    parser.add_argument("--use-seed-ensemble", action="store_true", help="Explain 5-seed ANN ensemble instead of single tuned ANN")
    args = parser.parse_args()

    out_dir = ROOT / "results" / "D1_extended" / "smoke" if args.smoke_test else ROOT / "results" / "D1_extended"
    fig_dir = ROOT / "D1" / "figures" / "smoke" if args.smoke_test else ROOT / "D1" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    params_csv = out_dir / "tuning_params_per_fold.csv"
    if not params_csv.exists():
        raise FileNotFoundError(f"Missing {params_csv}. Run run_ann_enhanced.py first.")
    fold_params = _load_fold_params(params_csv)

    X, y = load_dataset("D1", drop_duplicates=True)
    splits = get_outer_splits(X, y)
    if args.smoke_test:
        splits = splits[:2]

    models_cfg = [
        ("Enhanced ANN", "ann", "PyTorch ANN (Optuna TPE)", "PyTorch ANN"),
        ("CatBoost", "catboost", "CatBoost (Optuna TPE)", "CatBoost"),
        ("Random Forest", "rf", "Random Forest (Optuna TPE)", "Random Forest"),
    ]

    fold_shap_imp: dict[str, list[np.ndarray]] = {m[0]: [] for m in models_cfg}
    fold_perm_imp: dict[str, list[np.ndarray]] = {m[0]: [] for m in models_cfg}
    all_shap_vals: dict[str, list[np.ndarray]] = {m[0]: [] for m in models_cfg}
    all_X_disp: dict[str, list[np.ndarray]] = {m[0]: [] for m in models_cfg}
    sanity_rows: list[dict] = []
    oof_records: list[dict] = []
    feature_names: list[str] | None = None

    # Store Repeat 0 (folds 0..4, or 0..1 in smoke test) fitted objects for local TP/TN/FP/FN plots
    repeat0_cache: dict[int, dict] = {}
    n_rep0 = min(5, len(splits))

    for k, (tr, te) in enumerate(splits):
        print(f"[XAI] Fold {k+1}/{len(splits)}...", flush=True)
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_te, y_te = X.iloc[te], y.iloc[te]

        fold_probs: dict[str, np.ndarray] = {}
        fold_objs: dict[str, dict] = {}

        for disp, kind, log_key, base_key in models_cfg:
            p = fold_params[log_key][k]
            if disp == "Enhanced ANN" and args.use_seed_ensemble:
                est = SeedEnsembleANN(
                    n_seeds=5,
                    hidden_dims=ARCH_MAP[p["arch"]],
                    activation=p["activation"],
                    dropout=float(p["dropout"]),
                    weight_decay=float(p["weight_decay"]),
                    use_batch_norm=bool(p["use_batch_norm"]),
                    optimizer=p["optimizer"],
                    lr=float(p["lr"]),
                    lr_schedule=p["lr_schedule"],
                    batch_size=int(p["batch_size"]),
                    max_epochs=100,
                    early_stopping=True,
                    val_frac=0.15,
                    patience=12,
                    random_state=SEED,
                )
            else:
                est = build_estimator_from_params(base_key, p, seed=SEED)

            set_all_seeds(SEED)
            pipe = make_enhanced_pipeline(est, treat_chol_zero=True, add_missing_indicator=True, scale=True)
            pipe.fit(X_tr, y_tr)

            if feature_names is None:
                feature_names = get_transformed_feature_names(pipe, list(X.columns))

            X_tr_t = pipe[:-1].transform(X_tr)
            X_te_t = pipe[:-1].transform(X_te)
            model_step = pipe.named_steps["model"]

            shap_res = compute_shap_values_fold(
                kind, model_step, X_tr_t, X_te_t,
                seed=SEED, bg_size=40, kernel_nsamples=120 if args.smoke_test else 160,
            )
            perm_imp = compute_perm_importance_fold(
                model_step, X_te_t, y_te.to_numpy(), n_repeats=15, seed=SEED
            )

            fold_shap_imp[disp].append(np.mean(np.abs(shap_res["shap_values"]), axis=0))
            fold_perm_imp[disp].append(perm_imp)
            all_shap_vals[disp].append(shap_res["shap_values"])
            all_X_disp[disp].append(X_te_t)

            sanity_rows.append({
                "check": "shap_additivity",
                "model": disp,
                "split": int(k),
                "output_space": shap_res["output_space"],
                "additivity_max_err": shap_res["additivity_max_err"],
                "additivity_mean_err": shap_res["additivity_mean_err"],
                "bg_samples": shap_res["bg_samples"],
                "passed": bool(shap_res["additivity_max_err"] < 1e-3),
            })

            probs = pipe.predict_proba(X_te)[:, 1]
            fold_probs[disp] = probs
            if k < n_rep0:
                fold_objs[disp] = {
                    "pipe": pipe,
                    "X_tr_t": X_tr_t,
                    "X_te_t": X_te_t,
                    "shap_values": shap_res["shap_values"],
                    "base_value": shap_res["base_value"],
                    "probs": probs,
                }

        if k < n_rep0:
            repeat0_cache[k] = {
                "te_idx": te,
                "X_te": X_te,
                "y_te": y_te,
                "objs": fold_objs,
            }

        for local_i, global_idx in enumerate(te):
            oof_records.append({
                "split": int(k),
                "repeat": int(k // 5),
                "sample_idx": int(global_idx),
                "y_true": int(y_te.iloc[local_i]),
                "prob_ann": float(fold_probs["Enhanced ANN"][local_i]),
                "prob_cb": float(fold_probs["CatBoost"][local_i]),
                "prob_rf": float(fold_probs["Random Forest"][local_i]),
                "pred_ann": int(fold_probs["Enhanced ANN"][local_i] >= 0.5),
                "pred_cb": int(fold_probs["CatBoost"][local_i] >= 0.5),
                "pred_rf": int(fold_probs["Random Forest"][local_i] >= 0.5),
            })

    assert feature_names is not None
    oof_df = pd.DataFrame(oof_records)
    oof_df.to_csv(out_dir / "xai_oof_predictions.csv", index=False)

    # 1. Global Importance Summary
    mean_shap, std_shap, mean_perm, std_perm = {}, {}, {}, {}
    glob_rows = []
    for m_name, _, _, _ in models_cfg:
        s_mat = np.vstack(fold_shap_imp[m_name])
        p_mat = np.vstack(fold_perm_imp[m_name])
        mean_shap[m_name] = s_mat.mean(axis=0)
        std_shap[m_name] = s_mat.std(axis=0, ddof=1) if len(s_mat) > 1 else np.zeros_like(mean_shap[m_name])
        mean_perm[m_name] = p_mat.mean(axis=0)
        std_perm[m_name] = p_mat.std(axis=0, ddof=1) if len(p_mat) > 1 else np.zeros_like(mean_perm[m_name])
        share = mean_shap[m_name] / (mean_shap[m_name].sum() + 1e-12) * 100.0
        for j, fname in enumerate(feature_names):
            glob_rows.append({
                "model": m_name,
                "feature": fname,
                "shap_mean_abs": float(mean_shap[m_name][j]),
                "shap_std_abs": float(std_shap[m_name][j]),
                "shap_share_pct": float(share[j]),
                "perm_mean": float(mean_perm[m_name][j]),
                "perm_std": float(std_perm[m_name][j]),
            })
    glob_df = pd.DataFrame(glob_rows)
    glob_df.to_csv(out_dir / "xai_global_importance.csv", index=False)

    plot_global_importance(mean_shap, std_shap, mean_perm, feature_names, fig_dir)
    plot_beeswarm_panel(
        {m: np.vstack(all_shap_vals[m]) for m in mean_shap},
        {m: np.vstack(all_X_disp[m]) for m in mean_shap},
        feature_names,
        fig_dir,
    )

    # 2. Agreement (Spearman, Kendall, Top-3, Top-5)
    agr_shap = compute_rank_agreement({f"{m} (SHAP)": mean_shap[m] for m in mean_shap}, feature_names)
    agr_perm = compute_rank_agreement({f"{m} (Perm)": mean_perm[m] for m in mean_perm}, feature_names)
    agr_within = pd.concat([
        compute_rank_agreement({f"{m} (SHAP)": mean_shap[m], f"{m} (Perm)": mean_perm[m]}, feature_names)
        for m in mean_shap
    ], ignore_index=True)
    agr_df = pd.concat([agr_shap, agr_perm, agr_within], ignore_index=True)
    agr_df.to_csv(out_dir / "xai_agreement.csv", index=False)

    # 3. Stability across folds + across 5 ANN seeds (fold 0)
    stab_rows = []
    for m_name in mean_shap:
        s_mat = np.vstack(fold_shap_imp[m_name])
        p_mat = np.vstack(fold_perm_imp[m_name])
        rho_s, tau_s = _pairwise_fold_stability(s_mat)
        rho_p, tau_p = _pairwise_fold_stability(p_mat)
        stab_rows.append({
            "scope": f"Across {len(splits)} outer folds ({m_name} SHAP)",
            "mean_spearman_rho": rho_s,
            "mean_kendall_tau": tau_s,
        })
        stab_rows.append({
            "scope": f"Across {len(splits)} outer folds ({m_name} Perm)",
            "mean_spearman_rho": rho_p,
            "mean_kendall_tau": tau_p,
        })

    # Seed stability for Enhanced ANN on fold 0
    tr0, te0 = splits[0]
    X_tr0, y_tr0 = X.iloc[tr0], y.iloc[tr0]
    X_te0 = X.iloc[te0]
    p0 = fold_params["PyTorch ANN (Optuna TPE)"][0]
    seed_imps = []
    for s_off in range(5):
        s_val = SEED + s_off * 101
        est_s = build_estimator_from_params("PyTorch ANN", p0, seed=s_val)
        pipe_s = make_enhanced_pipeline(est_s, treat_chol_zero=True, add_missing_indicator=True, scale=True)
        pipe_s.fit(X_tr0, y_tr0)
        res_s = compute_shap_values_fold(
            "ann", pipe_s.named_steps["model"],
            pipe_s[:-1].transform(X_tr0), pipe_s[:-1].transform(X_te0),
            seed=SEED, bg_size=40, kernel_nsamples=120,
        )
        seed_imps.append(np.mean(np.abs(res_s["shap_values"]), axis=0))
    rho_seed, tau_seed = _pairwise_fold_stability(np.vstack(seed_imps))
    stab_rows.append({
        "scope": "Across 5 ANN training seeds (Fold 0 SHAP)",
        "mean_spearman_rho": rho_seed,
        "mean_kendall_tau": tau_seed,
    })
    pd.DataFrame(stab_rows).to_csv(out_dir / "xai_stability.csv", index=False)

    # 4. Correlated features check (Spearman |r| >= 0.25)
    corr_mat = X.corr(method="spearman")
    corr_pairs = []
    cols = list(X.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = float(corr_mat.iloc[i, j])
            if abs(r) >= 0.25:
                corr_pairs.append({"feature_1": cols[i], "feature_2": cols[j], "spearman_r": r})
    pd.DataFrame(corr_pairs).sort_values("spearman_r", key=np.abs, ascending=False).to_csv(
        out_dir / "xai_correlated_features.csv", index=False
    )

    # 5. V8 Sanity checks: Additivity + Noise feature permutation importance
    noise_df = run_noise_feature_sanity(
        X_tr0, y_tr0, X_te0, y.iloc[te0],
        fold_params["PyTorch ANN (Optuna TPE)"][0],
        fold_params["CatBoost (Optuna TPE)"][0],
        fold_params["Random Forest (Optuna TPE)"][0],
        seed=SEED,
    )
    noise_df.to_csv(out_dir / "xai_noise_sanity.csv", index=False)
    pd.DataFrame(sanity_rows).to_csv(out_dir / "xai_additivity_sanity.csv", index=False)

    # 6. Local Explanations: 4 patients (TP, TN, FP, FN) from Repeat 0 held-out predictions
    rep0_df = oof_df[oof_df["repeat"] == 0].copy()
    tp_cand = rep0_df[(rep0_df["y_true"] == 1) & (rep0_df["pred_ann"] == 1) & (rep0_df["pred_cb"] == 1)]
    tn_cand = rep0_df[(rep0_df["y_true"] == 0) & (rep0_df["pred_ann"] == 0) & (rep0_df["pred_cb"] == 0)]
    fp_cand = rep0_df[(rep0_df["y_true"] == 0) & (rep0_df["pred_ann"] == 1)]
    fn_cand = rep0_df[(rep0_df["y_true"] == 1) & (rep0_df["pred_ann"] == 0)]

    chosen = {}
    for tag, cand, sort_col, asc in [
        ("TP", tp_cand if len(tp_cand) else rep0_df[rep0_df["y_true"] == 1], "prob_ann", False),
        ("TN", tn_cand if len(tn_cand) else rep0_df[rep0_df["y_true"] == 0], "prob_ann", True),
        ("FP", fp_cand if len(fp_cand) else rep0_df[(rep0_df["y_true"] == 0)], "prob_ann", False),
        ("FN", fn_cand if len(fn_cand) else rep0_df[(rep0_df["y_true"] == 1)], "prob_ann", True),
    ]:
        row = cand.sort_values(sort_col, ascending=asc).iloc[0]
        chosen[tag] = row

    local_rows = []
    for tag, rec in chosen.items():
        k = int(rec["split"])
        sidx = int(rec["sample_idx"])
        cache = repeat0_cache[k]
        local_pos = list(cache["te_idx"]).index(sidx)
        raw_row = cache["X_te"].iloc[local_pos]

        ann_o = cache["objs"]["Enhanced ANN"]
        cb_o = cache["objs"]["CatBoost"]
        lime_ann = explain_lime_instance(
            ann_o["X_tr_t"], ann_o["X_te_t"][local_pos], feature_names,
            lambda x: ann_o["pipe"].named_steps["model"].predict_proba(np.asarray(x, dtype=np.float32)),
            seed=SEED,
        )
        lime_cb = explain_lime_instance(
            cb_o["X_tr_t"], cb_o["X_te_t"][local_pos], feature_names,
            lambda x: cb_o["pipe"].named_steps["model"].predict_proba(np.asarray(x, dtype=float)),
            seed=SEED,
        )

        plot_local_patient_comparison(
            patient_tag=tag,
            sample_idx=sidx,
            y_true=int(rec["y_true"]),
            ann_prob=float(rec["prob_ann"]),
            cb_prob=float(rec["prob_cb"]),
            feature_names=feature_names,
            raw_row=raw_row,
            ann_sv=ann_o["shap_values"][local_pos],
            ann_base=ann_o["base_value"],
            cb_sv=cb_o["shap_values"][local_pos],
            cb_base=cb_o["base_value"],
            lime_ann=lime_ann,
            lime_cb=lime_cb,
            out_path=fig_dir / f"xai_local_{tag}.png",
        )
        local_rows.append({
            "case": tag,
            "sample_idx": sidx,
            "split": k,
            "y_true": int(rec["y_true"]),
            "prob_ann": float(rec["prob_ann"]),
            "prob_cb": float(rec["prob_cb"]),
            "prob_rf": float(rec["prob_rf"]),
            "top_ann_shap": ", ".join(f"{feature_names[i]}({ann_o['shap_values'][local_pos][i]:+.3f})" for i in np.argsort(-np.abs(ann_o["shap_values"][local_pos]))[:4]),
            "top_cb_shap": ", ".join(f"{feature_names[i]}({cb_o['shap_values'][local_pos][i]:+.3f})" for i in np.argsort(-np.abs(cb_o["shap_values"][local_pos]))[:4]),
            "top_ann_lime": "; ".join(f"{k_l} ({v_l:+.3f})" for k_l, v_l in lime_ann[:3]),
            "top_cb_lime": "; ".join(f"{k_l} ({v_l:+.3f})" for k_l, v_l in lime_cb[:3]),
            **raw_row.to_dict(),
        })
    pd.DataFrame(local_rows).to_csv(out_dir / "xai_local_patients.csv", index=False)

    # 7. Error Analysis (on all out-of-fold predictions + Repeat 0 unique patient feature patterns)
    oof_df["ann_ok"] = oof_df["pred_ann"] == oof_df["y_true"]
    oof_df["cb_ok"] = oof_df["pred_cb"] == oof_df["y_true"]
    oof_df["rf_ok"] = oof_df["pred_rf"] == oof_df["y_true"]

    groups = {
        "ANN_wrong_CB_right": (~oof_df["ann_ok"]) & oof_df["cb_ok"],
        "CB_wrong_ANN_right": oof_df["ann_ok"] & (~oof_df["cb_ok"]),
        "All_3_wrong": (~oof_df["ann_ok"]) & (~oof_df["cb_ok"]) & (~oof_df["rf_ok"]),
        "All_3_right": oof_df["ann_ok"] & oof_df["cb_ok"] & oof_df["rf_ok"],
    }
    err_rows = []
    for gname, mask in groups.items():
        sub = oof_df[mask]
        feat_sub = X.iloc[sub["sample_idx"].to_numpy()] if len(sub) > 0 else X.iloc[0:0]
        rec = {
            "error_group": gname,
            "n_oof_evals": int(len(sub)),
            "unique_patients": int(sub["sample_idx"].nunique()),
            "pct_of_evals": float(len(sub) / len(oof_df) * 100.0),
            "positive_target_rate": float(sub["y_true"].mean()) if len(sub) > 0 else np.nan,
            "zero_chol_rate": float((feat_sub["cholesterol"] == 0).mean()) if len(sub) > 0 else np.nan,
        }
        for col in X.columns:
            rec[f"mean_{col}"] = float(feat_sub[col].mean()) if len(sub) > 0 else np.nan
        err_rows.append(rec)
    pd.DataFrame(err_rows).to_csv(out_dir / "xai_error_analysis.csv", index=False)

    print("\n=== XAI AGREEMENT ===")
    print(agr_df[["pair", "spearman_rho", "kendall_tau", "top3_overlap", "top5_overlap"]].round(3).to_string(index=False))
    print("\n=== V8 ADDITIVITY SANITY ===")
    print(pd.DataFrame(sanity_rows).groupby("model")["additivity_max_err"].max())
    print("\n=== V8 NOISE SANITY ===")
    print(noise_df.to_string(index=False))


if __name__ == "__main__":
    main()
