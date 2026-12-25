"""Stage 1 runner: Nested CV tuning (TPE vs Random Search), ablations, stats, and robustness.

Usage:
    python run_ann_enhanced.py --smoke-test
    python run_ann_enhanced.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression

from src.ann import PyTorchTabularClassifier, SeedEnsembleANN, make_enhanced_pipeline, set_all_seeds
from D1.load_dataset import load_dataset
from src.evaluate import COLUMNS as COLS
from src.stats_and_robustness import compare_model_pairs, run_corruption_experiment
from src.tuning import (
    SEARCH_SPACE_SPECS,
    SEED,
    build_estimator_from_params,
    compute_metrics_row,
    get_outer_splits,
    run_nested_cv_for_model,
)


def _eval_fixed_pipeline_cv(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    family: str,
    builder,
    treat_chol_zero: bool,
    add_missing_indicator: bool,
    n_folds_limit: int | None,
    cache_dir: Path,
) -> list[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in model_name)
    splits = get_outer_splits(X, y)
    if n_folds_limit is not None:
        splits = splits[:n_folds_limit]
    rows = []
    for k, (tr, te) in enumerate(splits):
        fpath = cache_dir / f"fixed_{safe}_fold{k:02d}.json"
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                rows.append(json.load(f))
            continue
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_te, y_te = X.iloc[te], y.iloc[te]
        set_all_seeds(SEED)
        est = builder(k)
        pipe = make_enhanced_pipeline(
            est,
            treat_chol_zero=treat_chol_zero,
            add_missing_indicator=add_missing_indicator,
            scale=True,
        )
        t0 = time.time()
        pipe.fit(X_tr, y_tr)
        dt = time.time() - t0
        row, _ = compute_metrics_row("D1", model_name, family, "strict", k, pipe, X_tr, y_tr, X_te, y_te, dt)
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(row, f)
        rows.append(row)
    return rows


def _summarize(df: pd.DataFrame) -> pd.DataFrame:
    strict = df[df["protocol"] == "strict"]
    g = strict.groupby(["model", "family"], sort=False).agg(
        n_splits=("split", "count"),
        acc_mean=("accuracy", "mean"),
        acc_std=("accuracy", "std"),
        prec_mean=("precision", "mean"),
        rec_mean=("recall", "mean"),
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        roc_auc_mean=("roc_auc", "mean"),
        roc_auc_std=("roc_auc", "std"),
        pr_auc_mean=("pr_auc", "mean"),
        train_acc_mean=("train_accuracy", "mean"),
        fit_time_mean=("fit_time", "mean"),
    ).reset_index()
    return g.sort_values("acc_mean", ascending=False).reset_index(drop=True)


def _plot_ablation(ablation_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    d = ablation_df.iloc[::-1]
    ax.barh(d["variant"], d["acc_mean"] * 100, xerr=d["acc_std"] * 100, color="#4c72b0", capsize=3)
    ax.set_xlim(75, 93)
    ax.set_xlabel("Strict CV Accuracy (%) — mean ± std")
    ax.set_title("Enhanced ANN Ablation Study (D1 Heart Disease)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_tuned_comparison(summary_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    d = summary_df.iloc[::-1]
    colors = [
        "#9467bd" if "ANN" in m else ("#2ca02c" if "Stacking" in m else "#d62728" if f == "boosting" else "#1f77b4")
        for m, f in zip(d["model"], d["family"])
    ]
    ax.barh(d["model"], d["acc_mean"] * 100, xerr=d["acc_std"] * 100, color=colors, capsize=3)
    ax.set_xlim(75, 93)
    ax.set_xlabel("Strict CV Accuracy (%) — mean ± std")
    ax.set_title("Untuned vs Tuned Models (Equal Optuna TPE Budget, Strict Nested CV)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_robustness(rob_df: pd.DataFrame, out_path: Path) -> None:
    g = rob_df.groupby(["model", "corruption_type", "corruption_rate"], as_index=False).agg(
        acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std")
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for ax, ctype, title in zip(axes, ["noise", "missing"], ["Training Gaussian Noise", "Training Missingness (MCAR)"]):
        clean = g[g["corruption_rate"] == 0.0]
        sub = pd.concat([clean, g[g["corruption_type"] == ctype]], ignore_index=True)
        for m in sub["model"].unique():
            dm = sub[sub["model"] == m].sort_values("corruption_rate")
            ax.errorbar(
                dm["corruption_rate"] * 100,
                dm["acc_mean"] * 100,
                yerr=dm["acc_std"] * 100,
                marker="o",
                capsize=3,
                label=m,
            )
        ax.set_title(title)
        ax.set_xlabel("Training Corruption Rate (%)")
        ax.set_xticks([0, 10, 20])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Clean Test Accuracy (%)")
    axes[1].legend(loc="lower left", fontsize=8)
    fig.suptitle("Training-Only Corruption Robustness (Clean Held-Out Test Folds)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="Run 2 outer folds and 3 trials only")
    parser.add_argument("--n-trials", type=int, default=15, help="Optuna trial budget per outer fold")
    parser.add_argument("--inner-splits", type=int, default=3, help="Inner CV folds")
    args = parser.parse_args()

    n_folds_limit = 2 if args.smoke_test else None
    n_trials = 3 if args.smoke_test else args.n_trials
    inner_splits = 2 if args.smoke_test else args.inner_splits

    out_dir = ROOT / "results" / "D1_extended" / "smoke" if args.smoke_test else ROOT / "results" / "D1_extended"
    fig_dir = ROOT / "D1" / "figures" / "smoke" if args.smoke_test else ROOT / "D1" / "figures"
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset("D1", drop_duplicates=True)
    splits = get_outer_splits(X, y)
    if n_folds_limit is not None:
        splits = splits[:n_folds_limit]

    all_rows: list[dict] = []
    all_param_logs: list[dict] = []

    # 1. Import untuned baselines from Stage 0 results/D1.csv (matching splits)
    base_csv = pd.read_csv(ROOT / "results" / "D1.csv")
    untuned_names = ["ANN (MLP)", "CatBoost", "Random Forest", "LightGBM", "XGBoost"]
    sub_base = base_csv[(base_csv["protocol"] == "strict") & (base_csv["model"].isin(untuned_names))].copy()
    if n_folds_limit is not None:
        sub_base = sub_base[sub_base["split"] < n_folds_limit]
    sub_base["model"] = sub_base["model"].replace({"ANN (MLP)": "MLP (Untuned Sklearn)"})
    all_rows.extend(sub_base[COLS].to_dict("records"))

    # 2. Equal-budget Nested CV (Optuna TPE) for ANN and 4 Ensembles
    tuned_models = [
        ("PyTorch ANN", "PyTorch ANN (Optuna TPE)", "ann"),
        ("CatBoost", "CatBoost (Optuna TPE)", "boosting"),
        ("Random Forest", "Random Forest (Optuna TPE)", "bagging"),
        ("LightGBM", "LightGBM (Optuna TPE)", "boosting"),
        ("XGBoost", "XGBoost (Optuna TPE)", "boosting"),
    ]
    fold_params_by_model: dict[str, dict[int, dict]] = {}
    for model_key, disp_name, fam in tuned_models:
        print(f"[TPE] Running {disp_name} ({n_trials} trials, {inner_splits} inner folds)...", flush=True)
        rows, plogs, _ = run_nested_cv_for_model(
            X, y,
            model_key=model_key,
            display_name=disp_name,
            family=fam,
            sampler_name="tpe",
            n_trials=n_trials,
            inner_splits=inner_splits,
            treat_chol_zero=True,
            add_missing_indicator=True,
            n_folds_limit=n_folds_limit,
            cache_dir=cache_dir,
        )
        all_rows.extend(rows)
        all_param_logs.extend(plogs)
        fold_params_by_model[model_key] = {
            p["split"]: json.loads(p["best_params_json"]) for p in plogs
        }

    # 3. Random Search comparison at the exact same trial budget
    for model_key, disp_name, fam in [
        ("PyTorch ANN", "PyTorch ANN (Random Search)", "ann"),
    ]:
        print(f"[Random] Running {disp_name} ({n_trials} trials)...", flush=True)
        rows, plogs, _ = run_nested_cv_for_model(
            X, y,
            model_key=model_key,
            display_name=disp_name,
            family=fam,
            sampler_name="random",
            n_trials=n_trials,
            inner_splits=inner_splits,
            treat_chol_zero=True,
            add_missing_indicator=True,
            n_folds_limit=n_folds_limit,
            cache_dir=cache_dir,
        )
        all_rows.extend(rows)
        all_param_logs.extend(plogs)

    # 4. Ablation study (alone and cumulative)
    print("[Ablation] Running ANN ablation variants...", flush=True)
    ablation_rows: list[dict] = []

    # Baseline PyTorch ANN (minimal: 1 hidden layer 64, ReLU, Adam, no dropout/wd/BN/early_stopping, no chol=0)
    r_base = _eval_fixed_pipeline_cv(
        X, y, "ANN Abl0: Minimal PyTorch", "ann",
        lambda k: PyTorchTabularClassifier(
            hidden_dims=(64,), activation="relu", dropout=0.0, weight_decay=0.0,
            use_batch_norm=False, optimizer="adam", lr=1e-3, lr_schedule="none",
            batch_size=32, max_epochs=80, early_stopping=False, random_state=SEED
        ),
        treat_chol_zero=False, add_missing_indicator=False,
        n_folds_limit=n_folds_limit, cache_dir=cache_dir,
    )
    ablation_rows.extend(r_base)

    # Alone (a): + chol=0 imputation + missing indicator
    r_a = _eval_fixed_pipeline_cv(
        X, y, "ANN Abl1a: + chol=0 only", "ann",
        lambda k: PyTorchTabularClassifier(
            hidden_dims=(64,), activation="relu", dropout=0.0, weight_decay=0.0,
            use_batch_norm=False, optimizer="adam", lr=1e-3, lr_schedule="none",
            batch_size=32, max_epochs=80, early_stopping=False, random_state=SEED
        ),
        treat_chol_zero=True, add_missing_indicator=True,
        n_folds_limit=n_folds_limit, cache_dir=cache_dir,
    )
    ablation_rows.extend(r_a)

    # Alone (b): + regularization (dropout=0.25, weight_decay=1e-3, BN, early_stopping) without chol=0
    r_b = _eval_fixed_pipeline_cv(
        X, y, "ANN Abl1b: + reg & early_stop only", "ann",
        lambda k: PyTorchTabularClassifier(
            hidden_dims=(64,), activation="relu", dropout=0.25, weight_decay=1e-3,
            use_batch_norm=True, optimizer="adamw", lr=1e-3, lr_schedule="cosine",
            batch_size=32, max_epochs=120, early_stopping=True, val_frac=0.15, patience=15,
            random_state=SEED
        ),
        treat_chol_zero=False, add_missing_indicator=False,
        n_folds_limit=n_folds_limit, cache_dir=cache_dir,
    )
    ablation_rows.extend(r_b)

    # Cumulative (a + b): chol=0 + regularization (shallow 64)
    r_ab = _eval_fixed_pipeline_cv(
        X, y, "ANN Abl2: + chol=0 + reg (shallow 64)", "ann",
        lambda k: PyTorchTabularClassifier(
            hidden_dims=(64,), activation="relu", dropout=0.25, weight_decay=1e-3,
            use_batch_norm=True, optimizer="adamw", lr=1e-3, lr_schedule="cosine",
            batch_size=32, max_epochs=100, early_stopping=True, val_frac=0.15, patience=12,
            random_state=SEED
        ),
        treat_chol_zero=True, add_missing_indicator=True,
        n_folds_limit=n_folds_limit, cache_dir=cache_dir,
    )
    ablation_rows.extend(r_ab)

    # Architecture comparison (c): wide/medium (128, 64) vs deep (128, 64, 32) with chol=0 + reg
    r_med = _eval_fixed_pipeline_cv(
        X, y, "ANN Abl2b: + arch medium (128,64)", "ann",
        lambda k: PyTorchTabularClassifier(
            hidden_dims=(128, 64), activation="gelu", dropout=0.25, weight_decay=1e-3,
            use_batch_norm=True, optimizer="adamw", lr=1e-3, lr_schedule="cosine",
            batch_size=32, max_epochs=100, early_stopping=True, val_frac=0.15, patience=12,
            random_state=SEED
        ),
        treat_chol_zero=True, add_missing_indicator=True,
        n_folds_limit=n_folds_limit, cache_dir=cache_dir,
    )
    ablation_rows.extend(r_med)

    r_deep = _eval_fixed_pipeline_cv(
        X, y, "ANN Abl2c: + arch deep (128,64,32)", "ann",
        lambda k: PyTorchTabularClassifier(
            hidden_dims=(128, 64, 32), activation="gelu", dropout=0.25, weight_decay=1e-3,
            use_batch_norm=True, optimizer="adamw", lr=1e-3, lr_schedule="cosine",
            batch_size=32, max_epochs=100, early_stopping=True, val_frac=0.15, patience=12,
            random_state=SEED
        ),
        treat_chol_zero=True, add_missing_indicator=True,
        n_folds_limit=n_folds_limit, cache_dir=cache_dir,
    )
    ablation_rows.extend(r_deep)

    # Alone (c) without chol=0: Tuned ANN without chol=0 handling
    r_c_nochol, _, _ = run_nested_cv_for_model(
        X, y,
        model_key="PyTorch ANN",
        display_name="ANN Abl1c: Tuned (no chol=0)",
        family="ann",
        sampler_name="tpe",
        n_trials=n_trials,
        inner_splits=inner_splits,
        treat_chol_zero=False,
        add_missing_indicator=False,
        n_folds_limit=n_folds_limit,
        cache_dir=cache_dir,
    )
    ablation_rows.extend(r_c_nochol)

    # Cumulative (a + b + c): PyTorch ANN (Optuna TPE) already computed above!
    tpe_ann_rows = [r for r in all_rows if r["model"] == "PyTorch ANN (Optuna TPE)"]
    for r in tpe_ann_rows:
        r_copy = dict(r)
        r_copy["model"] = "ANN Abl3: + Tuned Arch (Optuna TPE)"
        ablation_rows.append(r_copy)

    # Cumulative (d): Seed Ensemble of 5 ANN seeds using each fold's TPE-best hyperparameters
    ann_fold_params = fold_params_by_model["PyTorch ANN"]
    from src.tuning import ARCH_MAP

    def _build_seed_ens(k: int):
        p = ann_fold_params[k]
        return SeedEnsembleANN(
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
            max_epochs=120,
            early_stopping=True,
            val_frac=0.15,
            patience=15,
            random_state=SEED,
        )

    r_seed_ens = _eval_fixed_pipeline_cv(
        X, y, "Enhanced ANN (5-Seed Ensemble)", "ann",
        _build_seed_ens,
        treat_chol_zero=True, add_missing_indicator=True,
        n_folds_limit=n_folds_limit, cache_dir=cache_dir,
    )
    all_rows.extend(r_seed_ens)
    for r in r_seed_ens:
        r_copy = dict(r)
        r_copy["model"] = "ANN Abl4: + 5-Seed Ensemble"
        ablation_rows.append(r_copy)

    # Cumulative (e): StackingClassifier(cv=5) with Enhanced ANN + CatBoost + RF + LightGBM -> LogisticRegression
    def _build_stack(k: int):
        ann_est = build_estimator_from_params("PyTorch ANN", fold_params_by_model["PyTorch ANN"][k], seed=SEED)
        cb_est = build_estimator_from_params("CatBoost", fold_params_by_model["CatBoost"][k], seed=SEED)
        rf_est = build_estimator_from_params("Random Forest", fold_params_by_model["Random Forest"][k], seed=SEED)
        lgbm_est = build_estimator_from_params("LightGBM", fold_params_by_model["LightGBM"][k], seed=SEED)
        return StackingClassifier(
            estimators=[("ann", ann_est), ("catboost", cb_est), ("rf", rf_est), ("lgbm", lgbm_est)],
            final_estimator=LogisticRegression(max_iter=1000, random_state=SEED),
            cv=5,
            n_jobs=1,
        )

    r_stack = _eval_fixed_pipeline_cv(
        X, y, "Stacking (ANN+CB+RF+LGBM)", "stacking",
        _build_stack,
        treat_chol_zero=True, add_missing_indicator=True,
        n_folds_limit=n_folds_limit, cache_dir=cache_dir,
    )
    all_rows.extend(r_stack)
    for r in r_stack:
        r_copy = dict(r)
        r_copy["model"] = "ANN Abl5: + Stacking(cv=5)"
        ablation_rows.append(r_copy)

    # Save main results CSV (R7 format)
    df_all = pd.DataFrame(all_rows)[COLS]
    df_all.to_csv(out_dir / "results_ann_enhanced.csv", index=False)

    # Save ablation summary
    df_abl_raw = pd.DataFrame(ablation_rows)[COLS]
    df_abl_raw.to_csv(out_dir / "ablation_ann_folds.csv", index=False)
    abl_summary = _summarize(df_abl_raw).rename(columns={"model": "variant"})
    abl_order = [
        "ANN Abl0: Minimal PyTorch",
        "ANN Abl1a: + chol=0 only",
        "ANN Abl1b: + reg & early_stop only",
        "ANN Abl2: + chol=0 + reg (shallow 64)",
        "ANN Abl2b: + arch medium (128,64)",
        "ANN Abl2c: + arch deep (128,64,32)",
        "ANN Abl1c: Tuned (no chol=0)",
        "ANN Abl3: + Tuned Arch (Optuna TPE)",
        "ANN Abl4: + 5-Seed Ensemble",
        "ANN Abl5: + Stacking(cv=5)",
    ]
    abl_summary["order"] = abl_summary["variant"].map({v: i for i, v in enumerate(abl_order)})
    abl_summary = abl_summary.sort_values("order").drop(columns=["order"]).reset_index(drop=True)
    abl_summary.to_csv(out_dir / "ablation_ann.csv", index=False)

    # Save tuning param logs + stability summary
    df_plogs = pd.DataFrame(all_param_logs)
    df_plogs.to_csv(out_dir / "tuning_params_per_fold.csv", index=False)

    stab_rows = []
    for (m_name, sampler), grp in df_plogs.groupby(["model", "sampler"]):
        parsed = pd.DataFrame([json.loads(s) for s in grp["best_params_json"]])
        for col in parsed.columns:
            vals = parsed[col]
            if pd.api.types.is_bool_dtype(vals) or not pd.api.types.is_numeric_dtype(vals):
                mode_val = vals.mode().iloc[0]
                mode_freq = float((vals == mode_val).mean())
                stab_rows.append({
                    "model": m_name, "sampler": sampler, "param": col,
                    "type": "categorical", "mode_or_median": str(mode_val),
                    "mode_freq_or_iqr": f"{mode_freq:.2f} ({vals.nunique()} unique)",
                })
            else:
                med = float(vals.median())
                iqr = float(vals.quantile(0.75) - vals.quantile(0.25))
                stab_rows.append({
                    "model": m_name, "sampler": sampler, "param": col,
                    "type": "numeric", "mode_or_median": f"{med:.4g}",
                    "mode_freq_or_iqr": f"IQR={iqr:.4g} [{vals.min():.4g}, {vals.max():.4g}]",
                })
    pd.DataFrame(stab_rows).to_csv(out_dir / "tuning_params_stability.csv", index=False)

    # Fairness audit table (V7)
    fairness = []
    for model_key, disp_name, _ in tuned_models:
        fairness.append({
            "model": disp_name,
            "tuning_method": "Optuna TPE (seed=42)",
            "trial_budget_per_fold": n_trials,
            "inner_cv": f"StratifiedKFold({inner_splits}, shuffle=True, seed=42)",
            "inner_metric": "roc_auc",
            "search_space": SEARCH_SPACE_SPECS[model_key],
        })
    fairness.append({
        "model": "PyTorch ANN (Random Search)",
        "tuning_method": "Optuna RandomSampler (seed=42)",
        "trial_budget_per_fold": n_trials,
        "inner_cv": f"StratifiedKFold({inner_splits}, shuffle=True, seed=42)",
        "inner_metric": "roc_auc",
        "search_space": SEARCH_SPACE_SPECS["PyTorch ANN"],
    })
    pd.DataFrame(fairness).to_csv(out_dir / "fairness_audit.csv", index=False)

    # Identify best tuned ensemble & best enhanced ANN for statistical & robustness comparison
    summary_all = _summarize(df_all)
    summary_all.to_csv(out_dir / "summary_ann_enhanced.csv", index=False)

    tuned_ensembles = summary_all[summary_all["model"].isin([
        "CatBoost (Optuna TPE)", "Random Forest (Optuna TPE)", "LightGBM (Optuna TPE)", "XGBoost (Optuna TPE)"
    ])]
    best_ens_name = tuned_ensembles.iloc[0]["model"]
    best_ens_key = best_ens_name.replace(" (Optuna TPE)", "")

    ann_candidates = summary_all[summary_all["model"].isin(["PyTorch ANN (Optuna TPE)", "Enhanced ANN (5-Seed Ensemble)"])]
    best_ann_name = ann_candidates.iloc[0]["model"]

    n_tr_avg = float(np.mean([len(tr) for tr, _ in splits]))
    n_te_avg = float(np.mean([len(te) for _, te in splits]))

    pairs = [
        ("Best Enhanced ANN vs Untuned MLP", best_ann_name, "MLP (Untuned Sklearn)"),
        ("Single Tuned ANN vs Untuned MLP", "PyTorch ANN (Optuna TPE)", "MLP (Untuned Sklearn)"),
        (f"Best Enhanced ANN vs {best_ens_name}", best_ann_name, best_ens_name),
        ("Best Enhanced ANN vs Untuned CatBoost", best_ann_name, "CatBoost"),
        ("Tuned ANN (TPE) vs Tuned ANN (Random Search)", "PyTorch ANN (Optuna TPE)", "PyTorch ANN (Random Search)"),
        (f"Stacking (ANN+CB+RF+LGBM) vs {best_ens_name}", "Stacking (ANN+CB+RF+LGBM)", best_ens_name),
        (f"{best_ens_name} vs Untuned {best_ens_key}", best_ens_name, best_ens_key),
    ]
    stats_df = compare_model_pairs(df_all, pairs, n_train=n_tr_avg, n_test=n_te_avg)
    stats_df.to_csv(out_dir / "stats_comparison.csv", index=False)

    # Robustness experiment (10% and 20% training-only corruption)
    print(f"[Robustness] Running training-only corruption ({best_ann_name} vs {best_ens_name})...", flush=True)
    rob_specs = [
        ("Enhanced ANN (PyTorch TPE)", "PyTorch ANN", "ann", fold_params_by_model["PyTorch ANN"]),
        (best_ens_name, best_ens_key, "boosting" if best_ens_key != "Random Forest" else "bagging", fold_params_by_model[best_ens_key]),
    ]
    rob_df = run_corruption_experiment(
        X, y,
        model_specs=rob_specs,
        rates=(0.0, 0.10, 0.20),
        corruption_types=("noise", "missing"),
        n_folds_limit=n_folds_limit,
        treat_chol_zero=True,
        add_missing_indicator=True,
        cache_file=out_dir / "robustness_corruption.csv",
        seed=SEED,
    )

    # Plots
    _plot_ablation(abl_summary, fig_dir / "ann_ablation.png")
    _plot_tuned_comparison(summary_all, fig_dir / "tuned_models_comparison.png")
    _plot_robustness(rob_df, fig_dir / "robustness_corruption.png")

    print("\n=== SUMMARY ===", flush=True)
    print(summary_all[["model", "acc_mean", "acc_std", "f1_mean", "roc_auc_mean", "fit_time_mean"]].round(4).to_string(index=False))
    print("\n=== STATS (accuracy) ===", flush=True)
    print(stats_df[stats_df["metric"] == "accuracy"][["comparison", "mean_diff_a_minus_b", "nb_p_raw", "nb_p_holm", "wilcoxon_p_raw", "wilcoxon_p_holm", "cohens_dz"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
