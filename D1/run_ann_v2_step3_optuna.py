"""Step 3 (Optuna 50-trial tuning): Tune ANN v2 (a+e1) and CatBoost (with/without cat_features).

Rules:
- Strictly uses inner CV (StratifiedKFold(3, shuffle=True, seed=42)) on each outer
  fold's training set. Outer test folds are NEVER touched.
- Criterion: minimize mean inner log-loss across 50 Optuna TPE trials.
- Every Optuna trial is persisted to SQLite (load_if_exists=True) for crash recovery.
- ANN v2 tunes with 1 seed (seed=42); 10-seed ensemble is reserved for Step 4 final fit.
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
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from D1.load_dataset import load_dataset
from src.ann import SEED, make_enhanced_pipeline, set_all_seeds
from src.ann_v2 import TabularANNv2Classifier, make_v2_pipeline
from src.tuning import ARCH_MAP, get_outer_splits

optuna.logging.set_verbosity(optuna.logging.WARNING)

NUM_INDICES = (0, 3, 4, 7, 9)
CAT_INDICES = (2, 6, 10)


class CatBoostWithCats(BaseEstimator, ClassifierMixin):
    """Sklearn wrapper passing integer categorical columns as cat_features to CatBoost."""

    def __init__(
        self,
        cat_indices: tuple[int, ...] = CAT_INDICES,
        iterations: int = 300,
        depth: int = 6,
        learning_rate: float = 0.03,
        l2_leaf_reg: float = 3.0,
        random_strength: float = 1.0,
        subsample: float = 0.8,
        random_seed: int = SEED,
    ):
        self.cat_indices = cat_indices
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.random_strength = random_strength
        self.subsample = subsample
        self.random_seed = random_seed

    def _to_df(self, X) -> pd.DataFrame:
        arr = np.asarray(X, dtype=float)
        df = pd.DataFrame(arr, columns=[f"f{i}" for i in range(arr.shape[1])])
        for c in self.cat_indices:
            df[f"f{c}"] = np.round(df[f"f{c}"]).astype(int)
        return df

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        df = self._to_df(X)
        cat_cols = [f"f{c}" for c in self.cat_indices]
        self.model_ = CatBoostClassifier(
            iterations=int(self.iterations),
            depth=int(self.depth),
            learning_rate=float(self.learning_rate),
            l2_leaf_reg=float(self.l2_leaf_reg),
            random_strength=float(self.random_strength),
            subsample=float(self.subsample),
            bootstrap_type="Bernoulli",
            cat_features=cat_cols,
            verbose=0,
            random_seed=int(self.random_seed),
            thread_count=1,
            allow_writing_files=False,
        )
        self.model_.fit(df, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model_.predict_proba(self._to_df(X))

    def predict(self, X) -> np.ndarray:
        return self.model_.predict(self._to_df(X))


def _suggest_params(trial: optuna.Trial, model_key: str) -> dict:
    if model_key == "ann_v2":
        return {
            "d_cat_emb": trial.suggest_categorical("d_cat_emb", [2, 4, 8]),
            "arch": trial.suggest_categorical("arch", ["64", "128", "64_32", "128_64", "128_64_32"]),
            "activation": trial.suggest_categorical("activation", ["relu", "gelu", "silu"]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.45),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "lr": trial.suggest_float("lr", 3e-4, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
            "use_batch_norm": trial.suggest_categorical("use_batch_norm", [True, False]),
            "lr_schedule": trial.suggest_categorical("lr_schedule", ["cosine", "plateau"]),
        }
    if model_key in ("cb_nocat", "cb_cat"):
        return {
            "iterations": trial.suggest_int("iterations", 150, 600),
            "depth": trial.suggest_int("depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.0, 5.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    raise ValueError(f"Unknown model_key: {model_key}")


def _build_pipe(model_key: str, params: dict, seed: int = SEED):
    if model_key == "ann_v2":
        est = TabularANNv2Classifier(
            num_indices=NUM_INDICES,
            num_emb_type="none",
            cat_indices=CAT_INDICES,
            d_cat_emb=int(params["d_cat_emb"]),
            hidden_dims=ARCH_MAP[params["arch"]],
            activation=params["activation"],
            dropout=float(params["dropout"]),
            weight_decay=float(params["weight_decay"]),
            use_batch_norm=bool(params["use_batch_norm"]),
            optimizer="adamw",
            lr=float(params["lr"]),
            lr_schedule=params["lr_schedule"],
            batch_size=int(params["batch_size"]),
            max_epochs=120,
            early_stopping=True,
            val_frac=0.15,
            patience=15,
            label_smoothing=0.0,
            random_state=seed,
        )
        return make_v2_pipeline(est, cat_indices=CAT_INDICES, treat_chol_zero=True, add_missing_indicator=True)

    if model_key == "cb_nocat":
        est = CatBoostClassifier(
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
            allow_writing_files=False,
        )
        return make_enhanced_pipeline(est, treat_chol_zero=True, add_missing_indicator=True, scale=True)

    if model_key == "cb_cat":
        est = CatBoostWithCats(
            cat_indices=CAT_INDICES,
            iterations=int(params["iterations"]),
            depth=int(params["depth"]),
            learning_rate=float(params["learning_rate"]),
            l2_leaf_reg=float(params["l2_leaf_reg"]),
            random_strength=float(params["random_strength"]),
            subsample=float(params["subsample"]),
            random_seed=seed,
        )
        return make_v2_pipeline(est, cat_indices=CAT_INDICES, treat_chol_zero=True, add_missing_indicator=True)

    raise ValueError(f"Unknown model_key: {model_key}")


def _tune_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_key: str,
    display_name: str,
    cache_dir: Path,
    n_trials: int = 50,
    inner_splits: int = 3,
) -> list[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    splits = get_outer_splits(X, y)
    fold_records = []

    for k, (tr, _) in enumerate(splits):
        done_file = cache_dir / f"{model_key}_fold{k:02d}_best.json"
        if done_file.exists():
            with open(done_file, "r", encoding="utf-8") as f:
                fold_records.append(json.load(f))
            continue

        X_tr_outer = X.iloc[tr].reset_index(drop=True)
        y_tr_outer = y.iloc[tr].reset_index(drop=True)
        skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=SEED)
        inner_folds = list(skf.split(X_tr_outer, y_tr_outer))

        db_path = cache_dir / f"{model_key}_fold{k:02d}.db"
        storage = f"sqlite:///{db_path.as_posix()}"
        study_name = f"{model_key}_fold{k:02d}"
        sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=10)
        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            direction="minimize",
            sampler=sampler,
            load_if_exists=True,
        )

        n_complete = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        remaining = max(0, n_trials - n_complete)
        t0 = time.time()

        if remaining > 0:
            def objective(trial: optuna.Trial) -> float:
                params = _suggest_params(trial, model_key)
                oof_prob = np.zeros(len(X_tr_outer), dtype=float)
                for in_tr, in_val in inner_folds:
                    set_all_seeds(SEED)
                    pipe = _build_pipe(model_key, params, seed=SEED)
                    pipe.fit(X_tr_outer.iloc[in_tr], y_tr_outer.iloc[in_tr])
                    oof_prob[in_val] = pipe.predict_proba(X_tr_outer.iloc[in_val])[:, 1]
                y_true = y_tr_outer.to_numpy()
                ll = float(log_loss(y_true, oof_prob))
                acc = float(accuracy_score(y_true, (oof_prob >= 0.5).astype(int)))
                auc = float(roc_auc_score(y_true, oof_prob))
                trial.set_user_attr("inner_accuracy", acc)
                trial.set_user_attr("inner_roc_auc", auc)
                return ll

            study.optimize(objective, n_trials=remaining, show_progress_bar=False)

        dt = time.time() - t0
        best_t = study.best_trial
        best_params = _suggest_params(optuna.trial.FixedTrial(best_t.params), model_key)
        rec = {
            "model_key": model_key,
            "display_name": display_name,
            "outer_fold": k,
            "n_trials_complete": len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]),
            "best_trial_number": int(best_t.number),
            "inner_log_loss": float(best_t.value),
            "inner_accuracy": float(best_t.user_attrs["inner_accuracy"]),
            "inner_roc_auc": float(best_t.user_attrs["inner_roc_auc"]),
            "tune_time_s": float(dt),
            "best_params_json": json.dumps(best_params, sort_keys=True),
        }
        with open(done_file, "w", encoding="utf-8") as f:
            json.dump(rec, f)
        fold_records.append(rec)
        print(
            f"[{model_key}] fold {k:02d}/14 done | inner_ll={rec['inner_log_loss']:.4f} "
            f"acc={rec['inner_accuracy']:.4f} auc={rec['inner_roc_auc']:.4f} ({dt:.1f}s)",
            flush=True,
        )

    return fold_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "cb_nocat", "cb_cat", "ann_v2"],
    )
    parser.add_argument("--n-trials", type=int, default=50)
    args = parser.parse_args()

    out_dir = ROOT / "results" / "D1_ann_v2"
    cache_dir = out_dir / "cache_step3_optuna"
    X, y = load_dataset("D1", drop_duplicates=True)

    models_to_run = [
        ("cb_nocat", "CatBoost (Optuna 50, no cat_features)"),
        ("cb_cat", "CatBoost (Optuna 50, with cat_features)"),
        ("ann_v2", "ANN v2 (a+e1, Optuna 50, 1-seed inner)"),
    ]
    if args.model != "all":
        models_to_run = [m for m in models_to_run if m[0] == args.model]

    all_records = []
    for mk, disp in models_to_run:
        print(f"\n=== Tuning {disp} ({args.n_trials} trials, inner log-loss) ===", flush=True)
        recs = _tune_model(X, y, mk, disp, cache_dir, n_trials=args.n_trials, inner_splits=3)
        all_records.extend(recs)

    # Always aggregate all completed models present in cache_dir
    merged_records = []
    for mk, _ in [
        ("cb_nocat", ""),
        ("cb_cat", ""),
        ("ann_v2", ""),
    ]:
        for k in range(15):
            fpath = cache_dir / f"{mk}_fold{k:02d}_best.json"
            if fpath.exists():
                with open(fpath, "r", encoding="utf-8") as f:
                    merged_records.append(json.load(f))

    if merged_records:
        df_folds = pd.DataFrame(merged_records)
        df_folds.to_csv(out_dir / "step3_optuna_params_per_fold.csv", index=False)

        summary = (
            df_folds.groupby(["model_key", "display_name"], sort=False)
            .agg(
                n_outer_folds=("outer_fold", "count"),
                inner_log_loss_mean=("inner_log_loss", "mean"),
                inner_log_loss_std=("inner_log_loss", "std"),
                inner_acc_mean=("inner_accuracy", "mean"),
                inner_acc_std=("inner_accuracy", "std"),
                inner_auc_mean=("inner_roc_auc", "mean"),
                inner_auc_std=("inner_roc_auc", "std"),
                total_tune_time_s=("tune_time_s", "sum"),
            )
            .reset_index()
        )
        summary.to_csv(out_dir / "step3_optuna_inner_summary.csv", index=False)
        print("\n=== Step 3 Optuna Inner-CV Summary ===")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
