"""Step 4: Frozen external test evaluation on D1 (15 outer folds).

Evaluates the frozen Step 3 models against the 3 Step 0 reference models:
- Main model: ANN v2 (a+e1, Optuna 50, 10 seeds)
- Main CatBoost comparator: CatBoost (Optuna 50, no cat_features)
- Secondary CatBoost comparator: CatBoost (Optuna 50, with cat_features)
- Step 0 references: PyTorch ANN (Optuna TPE), Enhanced ANN (5-Seed Ensemble), CatBoost (untuned)

Computes: log_loss, accuracy, precision, recall, f1, roc_auc, pr_auc, fit_time,
train_accuracy, train_test_gap, plus Wilcoxon (Holm-corrected) & Nadeau-Bengio tests.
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
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from D1.load_dataset import load_dataset, make_pipeline as make_base_pipeline
from D1.run_ann_v2_step3_optuna import CAT_INDICES, NUM_INDICES, _build_pipe
from src.ann import SeedEnsembleANN, make_enhanced_pipeline, set_all_seeds
from src.ann_v2 import TabularANNv2Classifier, make_v2_pipeline
from src.stats_and_robustness import compare_model_pairs
from src.tuning import ARCH_MAP, SEED, build_estimator_from_params, get_outer_splits

SEEDS_10 = [SEED + i * 101 for i in range(10)]


def _compute_full_metrics(
    model_name: str,
    family: str,
    split: int,
    pipe,
    X_tr,
    y_tr,
    X_te,
    y_te,
    fit_time: float,
) -> dict:
    proba = pipe.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tr_pred = pipe.predict(X_tr)
    acc = float(accuracy_score(y_te, pred))
    tr_acc = float(accuracy_score(y_tr, tr_pred))
    return {
        "dataset": "D1",
        "model": model_name,
        "family": family,
        "protocol": "strict",
        "split": int(split),
        "log_loss": float(log_loss(y_te, proba)),
        "accuracy": acc,
        "precision": float(precision_score(y_te, pred, zero_division=0)),
        "recall": float(recall_score(y_te, pred)),
        "f1": float(f1_score(y_te, pred)),
        "roc_auc": float(roc_auc_score(y_te, proba)),
        "pr_auc": float(average_precision_score(y_te, proba)),
        "fit_time": float(fit_time),
        "train_accuracy": tr_acc,
        "train_test_gap": float(tr_acc - acc),
    }


def _build_ann_v2_10seed_pipe(params: dict):
    """Build 10-seed ensemble pipeline for ANN v2 using frozen per-fold Optuna params."""
    from sklearn.base import BaseEstimator, ClassifierMixin

    class _AnnV2SeedEnsemble(BaseEstimator, ClassifierMixin):
        def __init__(self, p: dict):
            self.p = p

        def fit(self, X, y):
            self.classes_ = np.unique(y)
            self.estimators_ = []
            for s in SEEDS_10:
                set_all_seeds(s)
                est = TabularANNv2Classifier(
                    num_indices=NUM_INDICES,
                    num_emb_type="none",
                    cat_indices=CAT_INDICES,
                    d_cat_emb=int(self.p["d_cat_emb"]),
                    hidden_dims=ARCH_MAP[self.p["arch"]],
                    activation=self.p["activation"],
                    dropout=float(self.p["dropout"]),
                    weight_decay=float(self.p["weight_decay"]),
                    use_batch_norm=bool(self.p["use_batch_norm"]),
                    optimizer="adamw",
                    lr=float(self.p["lr"]),
                    lr_schedule=self.p["lr_schedule"],
                    batch_size=int(self.p["batch_size"]),
                    max_epochs=120,
                    early_stopping=True,
                    val_frac=0.15,
                    patience=15,
                    label_smoothing=0.0,
                    random_state=s,
                )
                est.fit(X, y)
                self.estimators_.append(est)
            return self

        def predict_proba(self, X):
            probs = [e.predict_proba(X) for e in self.estimators_]
            return np.mean(probs, axis=0)

        def predict(self, X):
            p = self.predict_proba(X)
            return self.classes_[np.argmax(p, axis=1)]

    return make_v2_pipeline(
        _AnnV2SeedEnsemble(params),
        cat_indices=CAT_INDICES,
        treat_chol_zero=True,
        add_missing_indicator=True,
    )


def main() -> None:
    out_dir = ROOT / "results" / "D1_ann_v2"
    cache_dir = out_dir / "cache_step4"
    cache_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset("D1", drop_duplicates=True)
    splits = get_outer_splits(X, y)

    # Load frozen Optuna 50-trial params from Step 3
    params_df = pd.read_csv(out_dir / "step3_optuna_params_per_fold.csv")
    optuna_params = {}
    for mk in ["ann_v2", "cb_nocat", "cb_cat"]:
        sub = params_df[params_df["model_key"] == mk]
        optuna_params[mk] = {int(r["outer_fold"]): json.loads(r["best_params_json"]) for _, r in sub.iterrows()}

    # Load Step 0 15-trial ANN params for reference models
    step0_cache = out_dir / "cache_step0"
    step0_ann_params = {}
    for k in range(15):
        fpath = step0_cache / f"PyTorch_ANN__Optuna_TPE__tpe_t15_in3_cz1_ind1_fold{k:02d}.json"
        with open(fpath, "r", encoding="utf-8") as f:
            step0_ann_params[k] = json.loads(json.load(f)["param_log"]["best_params_json"])

    step0_folds_df = pd.read_csv(out_dir / "step0_reproduction_folds.csv")
    all_rows: list[dict] = []

    models_spec = [
        ("ann_v2_opt50_10s", "ANN v2 (a+e1, Optuna 50, 10 seeds)", "ann"),
        ("cb_nocat_opt50", "CatBoost (Optuna 50, no cat_features)", "boosting"),
        ("cb_cat_opt50", "CatBoost (Optuna 50, with cat_features)", "boosting"),
        ("ref_ann_opt15", "PyTorch ANN (Optuna TPE, ref)", "ann"),
        ("ref_ann_5seed", "Enhanced ANN (5-Seed Ensemble, ref)", "ann"),
        ("ref_cb_untuned", "CatBoost (untuned, ref)", "boosting"),
    ]

    for mkey, disp_name, fam in models_spec:
        print(f"[Step 4] Evaluating {disp_name} on 15 external folds...", flush=True)
        for k, (tr, te) in enumerate(splits):
            fpath = cache_dir / f"{mkey}_fold{k:02d}.json"
            if fpath.exists():
                with open(fpath, "r", encoding="utf-8") as f:
                    all_rows.append(json.load(f))
                continue

            X_tr, y_tr = X.iloc[tr], y.iloc[tr]
            X_te, y_te = X.iloc[te], y.iloc[te]
            set_all_seeds(SEED)

            t0 = time.time()
            if mkey == "ann_v2_opt50_10s":
                pipe = _build_ann_v2_10seed_pipe(optuna_params["ann_v2"][k])
                pipe.fit(X_tr, y_tr)
            elif mkey == "cb_nocat_opt50":
                pipe = _build_pipe("cb_nocat", optuna_params["cb_nocat"][k], seed=SEED)
                pipe.fit(X_tr, y_tr)
            elif mkey == "cb_cat_opt50":
                pipe = _build_pipe("cb_cat", optuna_params["cb_cat"][k], seed=SEED)
                pipe.fit(X_tr, y_tr)
            elif mkey == "ref_ann_opt15":
                est = build_estimator_from_params("PyTorch ANN", step0_ann_params[k], seed=SEED)
                pipe = make_enhanced_pipeline(est, treat_chol_zero=True, add_missing_indicator=True, scale=True)
                pipe.fit(X_tr, y_tr)
            elif mkey == "ref_ann_5seed":
                p = step0_ann_params[k]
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
                pipe = make_enhanced_pipeline(est, treat_chol_zero=True, add_missing_indicator=True, scale=True)
                pipe.fit(X_tr, y_tr)
            elif mkey == "ref_cb_untuned":
                cb = CatBoostClassifier(
                    iterations=300, verbose=0, random_seed=SEED, thread_count=1, allow_writing_files=False
                )
                pipe = make_base_pipeline(cb)
                pipe.fit(X_tr, y_tr)
            dt = time.time() - t0

            row = _compute_full_metrics(disp_name, fam, k, pipe, X_tr, y_tr, X_te, y_te, dt)
            # Reuse Step 0 fit_time for reference models if available
            if mkey.startswith("ref_"):
                orig_name = disp_name.replace(", ref)", ")")
                m_row = step0_folds_df[(step0_folds_df["model"] == orig_name) & (step0_folds_df["split"] == k)]
                if len(m_row) == 1:
                    assert abs(row["accuracy"] - float(m_row["accuracy"].iloc[0])) < 1e-12
                    assert abs(row["roc_auc"] - float(m_row["roc_auc"].iloc[0])) < 1e-12
                    row["fit_time"] = float(m_row["fit_time"].iloc[0])

            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(row, f)
            all_rows.append(row)

    df_folds = pd.DataFrame(all_rows)
    df_folds.to_csv(out_dir / "step4_external_folds.csv", index=False)

    summary = (
        df_folds.groupby(["model", "family"], sort=False)
        .agg(
            n_splits=("split", "count"),
            log_loss_mean=("log_loss", "mean"),
            log_loss_std=("log_loss", "std"),
            acc_mean=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            prec_mean=("precision", "mean"),
            rec_mean=("recall", "mean"),
            f1_mean=("f1", "mean"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            train_acc_mean=("train_accuracy", "mean"),
            train_test_gap_mean=("train_test_gap", "mean"),
            fit_time_mean=("fit_time", "mean"),
        )
        .reset_index()
        .sort_values("log_loss_mean", ascending=True)
        .reset_index(drop=True)
    )
    summary.to_csv(out_dir / "step4_external_summary.csv", index=False)

    # Statistical tests (Wilcoxon + Holm and Nadeau-Bengio)
    n_train = float(len(splits[0][0]))
    n_test = float(len(splits[0][1]))
    pairs = [
        ("ANN v2 vs PyTorch ANN (ref)", "ANN v2 (a+e1, Optuna 50, 10 seeds)", "PyTorch ANN (Optuna TPE, ref)"),
        ("ANN v2 vs Enhanced ANN 5-Seed (ref)", "ANN v2 (a+e1, Optuna 50, 10 seeds)", "Enhanced ANN (5-Seed Ensemble, ref)"),
        ("ANN v2 vs CatBoost (Optuna 50, no cat)", "ANN v2 (a+e1, Optuna 50, 10 seeds)", "CatBoost (Optuna 50, no cat_features)"),
        ("ANN v2 vs CatBoost (Optuna 50, with cat)", "ANN v2 (a+e1, Optuna 50, 10 seeds)", "CatBoost (Optuna 50, with cat_features)"),
        ("ANN v2 vs CatBoost (untuned, ref)", "ANN v2 (a+e1, Optuna 50, 10 seeds)", "CatBoost (untuned, ref)"),
    ]
    stats_df = compare_model_pairs(
        df_folds, pairs, n_train=n_train, n_test=n_test, metrics=("log_loss", "accuracy", "roc_auc", "f1")
    )
    stats_df.to_csv(out_dir / "step4_stats_comparison.csv", index=False)

    print("\n=== Step 4 External Test Summary (15 folds) ===")
    print(summary.to_string(index=False))
    print("\n=== Step 4 Statistical Tests ===")
    cols_show = [
        "comparison", "metric", "mean_diff_a_minus_b",
        "wilcoxon_p_raw", "wilcoxon_p_holm", "nb_p_raw", "nb_p_holm",
    ]
    print(stats_df[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
