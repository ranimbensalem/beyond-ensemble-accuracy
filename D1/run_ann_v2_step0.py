"""Step 0: Reproduce the reference metrics on D1 (strict protocol, 15 outer folds).

References to verify:
- PyTorch ANN (Optuna TPE): accuracy 0.8610, ROC-AUC 0.9203
- Enhanced ANN (5-Seed Ensemble): accuracy 0.8609, ROC-AUC 0.9228
- CatBoost (untuned): accuracy 0.8773, ROC-AUC 0.9325

Outputs written strictly to results/D1_ann_v2/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from catboost import CatBoostClassifier

from D1.load_dataset import load_dataset, make_pipeline as make_base_pipeline
from src.ann import SeedEnsembleANN, make_enhanced_pipeline, set_all_seeds
from src.tuning import (
    ARCH_MAP,
    SEED,
    compute_metrics_row,
    get_outer_splits,
    run_nested_cv_for_model,
)


def main() -> None:
    out_dir = ROOT / "results" / "D1_ann_v2"
    cache_dir = out_dir / "cache_step0"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset("D1", drop_duplicates=True)
    splits = get_outer_splits(X, y)
    all_rows: list[dict] = []

    # 1. CatBoost (untuned) — exact Stage 0 pipeline (no CholesterolZeroTransformer)
    print("[Step 0] Running CatBoost (untuned) across 15 folds...", flush=True)
    for k, (tr, te) in enumerate(splits):
        fpath = cache_dir / f"catboost_untuned_fold{k:02d}.json"
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                all_rows.append(json.load(f))
            continue
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_te, y_te = X.iloc[te], y.iloc[te]
        set_all_seeds(SEED)
        cb = CatBoostClassifier(
            iterations=300,
            verbose=0,
            random_seed=SEED,
            thread_count=1,
            allow_writing_files=False,
        )
        pipe = make_base_pipeline(cb)
        t0 = time.time()
        pipe.fit(X_tr, y_tr)
        dt = time.time() - t0
        row, _ = compute_metrics_row(
            "D1", "CatBoost (untuned)", "boosting", "strict", k, pipe, X_tr, y_tr, X_te, y_te, dt
        )
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(row, f)
        all_rows.append(row)

    # 2. PyTorch ANN (Optuna TPE) — 15 trials, 3 inner folds, seed=42
    print("[Step 0] Running PyTorch ANN (Optuna TPE, 15 trials, 3 inner folds)...", flush=True)
    ann_rows, ann_plogs, _ = run_nested_cv_for_model(
        X,
        y,
        model_key="PyTorch ANN",
        display_name="PyTorch ANN (Optuna TPE)",
        family="ann",
        sampler_name="tpe",
        n_trials=15,
        inner_splits=3,
        treat_chol_zero=True,
        add_missing_indicator=True,
        cache_dir=cache_dir,
        seed=SEED,
    )
    all_rows.extend(ann_rows)
    fold_params = {p["split"]: json.loads(p["best_params_json"]) for p in ann_plogs}

    # 3. Enhanced ANN (5-Seed Ensemble) — using each fold's TPE-best hyperparameters
    print("[Step 0] Running Enhanced ANN (5-Seed Ensemble)...", flush=True)
    for k, (tr, te) in enumerate(splits):
        fpath = cache_dir / f"ann_5seed_fold{k:02d}.json"
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                all_rows.append(json.load(f))
            continue
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_te, y_te = X.iloc[te], y.iloc[te]
        set_all_seeds(SEED)
        p = fold_params[k]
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
            max_epochs=120,
            early_stopping=True,
            val_frac=0.15,
            patience=15,
            random_state=SEED,
        )
        pipe = make_enhanced_pipeline(
            est, treat_chol_zero=True, add_missing_indicator=True, scale=True
        )
        t0 = time.time()
        pipe.fit(X_tr, y_tr)
        dt = time.time() - t0
        row, _ = compute_metrics_row(
            "D1", "Enhanced ANN (5-Seed Ensemble)", "ann", "strict", k, pipe, X_tr, y_tr, X_te, y_te, dt
        )
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(row, f)
        all_rows.append(row)

    folds_df = pd.DataFrame(all_rows)
    folds_df.to_csv(out_dir / "step0_reproduction_folds.csv", index=False)

    summary_df = (
        folds_df.groupby(["model", "family"], sort=False)
        .agg(
            n_splits=("split", "count"),
            acc_mean=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            prec_mean=("precision", "mean"),
            rec_mean=("recall", "mean"),
            f1_mean=("f1", "mean"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            train_acc_mean=("train_accuracy", "mean"),
            fit_time_mean=("fit_time", "mean"),
        )
        .reset_index()
    )
    summary_df.to_csv(out_dir / "step0_reproduction_summary.csv", index=False)

    print("\n=== Step 0 Reproduction Summary ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
