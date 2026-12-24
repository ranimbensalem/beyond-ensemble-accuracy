"""Nested CV hyperparameter tuning (Optuna TPE vs Random Search) with equal budgets and disk caching (Rules R1-R4, R8)."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from xgboost import XGBClassifier

from src.ann import PyTorchTabularClassifier, make_enhanced_pipeline, set_all_seeds

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
OUTER_N_SPLITS = 5
OUTER_N_REPEATS = 3

ARCH_MAP = {
    "64": (64,),
    "128": (128,),
    "64_32": (64, 32),
    "128_64": (128, 64),
    "128_64_32": (128, 64, 32),
}

SEARCH_SPACE_SPECS = {
    "PyTorch ANN": (
        "hidden_dims in {64, 128, 64-32, 128-64, 128-64-32}; "
        "activation in {relu, gelu, silu}; dropout in [0.0, 0.45]; "
        "weight_decay in [1e-6, 1e-2] (log); lr in [3e-4, 1e-2] (log); "
        "batch_size in {16, 32, 64}; use_batch_norm in {True, False}; "
        "lr_schedule in {cosine, plateau}; optimizer in {adam, adamw}"
    ),
    "CatBoost": (
        "iterations in [150, 600]; depth in [3, 7]; "
        "learning_rate in [0.01, 0.2] (log); l2_leaf_reg in [1.0, 15.0] (log); "
        "random_strength in [0.0, 5.0]; subsample in [0.6, 1.0]"
    ),
    "Random Forest": (
        "n_estimators in [100, 600]; max_depth in {None, 4..20}; "
        "min_samples_split in [2, 15]; min_samples_leaf in [1, 8]; "
        "max_features in {sqrt, log2, 0.5, 0.8}"
    ),
    "LightGBM": (
        "n_estimators in [100, 600]; num_leaves in [7, 63]; max_depth in [3, 10]; "
        "learning_rate in [0.01, 0.2] (log); min_child_samples in [5, 40]; "
        "subsample in [0.6, 1.0]; colsample_bytree in [0.6, 1.0]; "
        "reg_alpha, reg_lambda in [1e-6, 5.0] (log)"
    ),
    "XGBoost": (
        "n_estimators in [100, 600]; max_depth in [2, 8]; "
        "learning_rate in [0.01, 0.2] (log); min_child_weight in [1, 10]; "
        "subsample in [0.6, 1.0]; colsample_bytree in [0.6, 1.0]; "
        "reg_alpha, reg_lambda in [1e-6, 5.0] (log)"
    ),
}


def get_outer_splits(X: pd.DataFrame, y: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the exact 15 strict RepeatedStratifiedKFold(5, 3, random_state=42) splits."""
    rskf = RepeatedStratifiedKFold(
        n_splits=OUTER_N_SPLITS, n_repeats=OUTER_N_REPEATS, random_state=SEED
    )
    return [(tr, te) for tr, te in rskf.split(X, y)]


def hash_indices(tr: np.ndarray, te: np.ndarray) -> str:
    """Deterministic digest of outer split indices for V5 nested-CV auditing."""
    payload = f"{tr.tolist()}|{te.tolist()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def build_estimator_from_params(model_key: str, params: dict[str, Any], seed: int = SEED):
    """Instantiate a base classifier from tuned hyperparameters."""
    if model_key == "PyTorch ANN":
        arch_key = params["arch"]
        return PyTorchTabularClassifier(
            hidden_dims=ARCH_MAP[arch_key],
            activation=params["activation"],
            dropout=float(params["dropout"]),
            weight_decay=float(params["weight_decay"]),
            use_batch_norm=bool(params["use_batch_norm"]),
            optimizer=params["optimizer"],
            lr=float(params["lr"]),
            lr_schedule=params["lr_schedule"],
            batch_size=int(params["batch_size"]),
            max_epochs=100,
            early_stopping=True,
            val_frac=0.15,
            patience=12,
            random_state=seed,
        )
    if model_key == "CatBoost":
        return CatBoostClassifier(
            iterations=int(params["iterations"]),
            depth=int(params["depth"]),
            learning_rate=float(params["learning_rate"]),
            l2_leaf_reg=float(params["l2_leaf_reg"]),
            random_strength=float(params["random_strength"]),
            subsample=float(params["subsample"]),
            bootstrap_type="Bernoulli",
            verbose=0,
            random_seed=seed,
            thread_count=1,
        )
    if model_key == "Random Forest":
        max_depth = None if params["max_depth"] == 0 else int(params["max_depth"])
        mf = params["max_features"]
        if mf in ("0.5", "0.8"):
            mf = float(mf)
        return RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=max_depth,
            min_samples_split=int(params["min_samples_split"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=mf,
            random_state=seed,
            n_jobs=1,
        )
    if model_key == "LightGBM":
        return LGBMClassifier(
            n_estimators=int(params["n_estimators"]),
            num_leaves=int(params["num_leaves"]),
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            min_child_samples=int(params["min_child_samples"]),
            subsample=float(params["subsample"]),
            subsample_freq=1,
            colsample_bytree=float(params["colsample_bytree"]),
            reg_alpha=float(params["reg_alpha"]),
            reg_lambda=float(params["reg_lambda"]),
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
    if model_key == "XGBoost":
        return XGBClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            min_child_weight=int(params["min_child_weight"]),
            subsample=float(params["subsample"]),
            colsample_bytree=float(params["colsample_bytree"]),
            reg_alpha=float(params["reg_alpha"]),
            reg_lambda=float(params["reg_lambda"]),
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
    raise ValueError(f"Unknown model_key: {model_key}")


def suggest_params(trial: optuna.Trial, model_key: str) -> dict[str, Any]:
    """Sample hyperparameters for a given model family from a fixed search space."""
    if model_key == "PyTorch ANN":
        return {
            "arch": trial.suggest_categorical("arch", ["64", "128", "64_32", "128_64", "128_64_32"]),
            "activation": trial.suggest_categorical("activation", ["relu", "gelu", "silu"]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.45),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "lr": trial.suggest_float("lr", 3e-4, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
            "use_batch_norm": trial.suggest_categorical("use_batch_norm", [True, False]),
            "lr_schedule": trial.suggest_categorical("lr_schedule", ["cosine", "plateau"]),
            "optimizer": trial.suggest_categorical("optimizer", ["adam", "adamw"]),
        }
    if model_key == "CatBoost":
        return {
            "iterations": trial.suggest_int("iterations", 150, 600),
            "depth": trial.suggest_int("depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.0, 5.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    if model_key == "Random Forest":
        use_none = trial.suggest_categorical("use_max_depth_none", [True, False])
        md = 0 if use_none else trial.suggest_int("max_depth_int", 4, 20)
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_depth": md,
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 15),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", "0.5", "0.8"]),
        }
    if model_key == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 40),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-6, 5.0, log=True),
        }
    if model_key == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-6, 5.0, log=True),
        }
    raise ValueError(f"Unknown model_key: {model_key}")


def compute_metrics_row(
    ds: str,
    model_name: str,
    family: str,
    protocol: str,
    split: int,
    est,
    X_tr,
    y_tr,
    X_te,
    y_te,
    fit_time: float,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compute all R7 metrics plus predicted probabilities on the test split."""
    pred = est.predict(X_te)
    proba = est.predict_proba(X_te)[:, 1]
    tr_pred = est.predict(X_tr)
    row = {
        "dataset": ds,
        "model": model_name,
        "family": family,
        "protocol": protocol,
        "split": int(split),
        "accuracy": float(accuracy_score(y_te, pred)),
        "precision": float(precision_score(y_te, pred, zero_division=0)),
        "recall": float(recall_score(y_te, pred)),
        "f1": float(f1_score(y_te, pred)),
        "roc_auc": float(roc_auc_score(y_te, proba)),
        "pr_auc": float(average_precision_score(y_te, proba)),
        "fit_time": float(fit_time),
        "train_accuracy": float(accuracy_score(y_tr, tr_pred)),
    }
    return row, proba


def tune_one_outer_fold(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    outer_tr_idx: np.ndarray,
    outer_te_idx: np.ndarray,
    model_key: str,
    sampler_name: str = "tpe",
    n_trials: int = 20,
    inner_splits: int = 3,
    treat_chol_zero: bool = True,
    add_missing_indicator: bool = True,
    inner_metric: str = "roc_auc",
    seed: int = SEED,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Run inner CV Optuna tuning strictly on outer training data (Rules R2, R3)."""
    set_all_seeds(seed)
    skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    inner_folds = list(skf.split(X_tr, y_tr))

    # V5 audit: verify inner global indices are strictly disjoint from outer test indices
    outer_tr_set = set(outer_tr_idx.tolist())
    outer_te_set = set(outer_te_idx.tolist())
    assert outer_tr_set.isdisjoint(outer_te_set), "Outer train and test indices overlap!"
    for in_tr, in_val in inner_folds:
        g_tr = set(outer_tr_idx[in_tr].tolist())
        g_val = set(outer_tr_idx[in_val].tolist())
        assert g_tr.isdisjoint(g_val), "Inner train and val overlap!"
        assert g_tr.issubset(outer_tr_set) and g_val.issubset(outer_tr_set), "Inner fold leaked outside outer train!"
        assert g_tr.isdisjoint(outer_te_set) and g_val.isdisjoint(outer_te_set), "Inner fold touches outer test!"

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model_key)
        scores = []
        for in_tr, in_val in inner_folds:
            base = build_estimator_from_params(model_key, params, seed=seed)
            pipe = make_enhanced_pipeline(
                base,
                treat_chol_zero=treat_chol_zero,
                add_missing_indicator=add_missing_indicator,
                scale=True,
            )
            pipe.fit(X_tr.iloc[in_tr], y_tr.iloc[in_tr])
            if inner_metric == "roc_auc":
                s = roc_auc_score(y_tr.iloc[in_val], pipe.predict_proba(X_tr.iloc[in_val])[:, 1])
            else:
                s = accuracy_score(y_tr.iloc[in_val], pipe.predict(X_tr.iloc[in_val]))
            scores.append(float(s))
        return float(np.mean(scores))

    if sampler_name == "tpe":
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(6, max(1, n_trials // 3)))
    elif sampler_name == "random":
        sampler = optuna.samplers.RandomSampler(seed=seed)
    else:
        raise ValueError(f"Unsupported sampler: {sampler_name}")

    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_trial = study.best_trial
    best_params = suggest_params(optuna.trial.FixedTrial(best_trial.params), model_key)
    audit_info = {
        "outer_split_hash": hash_indices(outer_tr_idx, outer_te_idx),
        "n_outer_train": int(len(outer_tr_idx)),
        "n_outer_test": int(len(outer_te_idx)),
        "inner_splits": int(inner_splits),
        "inner_disjoint_verified": True,
        "best_inner_score": float(best_trial.value),
    }
    return best_params, float(best_trial.value), audit_info


def run_nested_cv_for_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_key: str,
    display_name: str,
    family: str,
    sampler_name: str = "tpe",
    n_trials: int = 20,
    inner_splits: int = 3,
    treat_chol_zero: bool = True,
    add_missing_indicator: bool = True,
    n_folds_limit: int | None = None,
    cache_dir: str | Path = "results/cache",
    seed: int = SEED,
    post_builder: Callable[[dict[str, Any], int], Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run nested CV across outer splits with per-fold disk caching."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    splits = get_outer_splits(X, y)
    if n_folds_limit is not None:
        splits = splits[:n_folds_limit]

    rows: list[dict[str, Any]] = []
    param_logs: list[dict[str, Any]] = []
    pred_records: list[dict[str, Any]] = []

    safe_tag = (
        f"{display_name}_{sampler_name}_t{n_trials}_in{inner_splits}_"
        f"cz{int(treat_chol_zero)}_ind{int(add_missing_indicator)}"
    )
    safe_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in safe_tag)

    for k, (tr, te) in enumerate(splits):
        fold_file = cache_path / f"{safe_tag}_fold{k:02d}.json"
        if fold_file.exists():
            with open(fold_file, "r", encoding="utf-8") as f:
                cached = json.load(f)
            rows.append(cached["row"])
            param_logs.append(cached["param_log"])
            pred_records.append(cached["pred_record"])
            continue

        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_te, y_te = X.iloc[te], y.iloc[te]

        t0 = time.time()
        best_params, best_inner, audit_info = tune_one_outer_fold(
            X_tr=X_tr,
            y_tr=y_tr,
            outer_tr_idx=tr,
            outer_te_idx=te,
            model_key=model_key,
            sampler_name=sampler_name,
            n_trials=n_trials,
            inner_splits=inner_splits,
            treat_chol_zero=treat_chol_zero,
            add_missing_indicator=add_missing_indicator,
            seed=seed,
        )

        if post_builder is not None:
            est = post_builder(best_params, seed)
        else:
            est = build_estimator_from_params(model_key, best_params, seed=seed)

        pipe = make_enhanced_pipeline(
            est,
            treat_chol_zero=treat_chol_zero,
            add_missing_indicator=add_missing_indicator,
            scale=True,
        )
        pipe.fit(X_tr, y_tr)
        fit_time = time.time() - t0

        row, proba = compute_metrics_row(
            "D1", display_name, family, "strict", k, pipe, X_tr, y_tr, X_te, y_te, fit_time
        )
        param_log = {
            "model": display_name,
            "base_key": model_key,
            "sampler": sampler_name,
            "split": int(k),
            "best_inner_roc_auc": float(best_inner),
            "outer_accuracy": float(row["accuracy"]),
            "outer_roc_auc": float(row["roc_auc"]),
            "outer_split_hash": audit_info["outer_split_hash"],
            "inner_disjoint_verified": audit_info["inner_disjoint_verified"],
            "best_params_json": json.dumps(best_params, sort_keys=True),
        }
        pred_record = {
            "model": display_name,
            "split": int(k),
            "test_indices": te.tolist(),
            "y_true": y_te.to_numpy().tolist(),
            "y_proba": proba.tolist(),
            "y_pred": (proba >= 0.5).astype(int).tolist(),
        }

        with open(fold_file, "w", encoding="utf-8") as f:
            json.dump({"row": row, "param_log": param_log, "pred_record": pred_record}, f)

        rows.append(row)
        param_logs.append(param_log)
        pred_records.append(pred_record)

    return rows, param_logs, pred_records
