"""Automated Stage 3 verification tests: V1 (Leakage), V2 (Label-shuffle), V5 (Nested-CV audit), V8 (XAI sanity)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from xgboost import XGBClassifier

from src.ann import PyTorchTabularClassifier, make_enhanced_pipeline, set_all_seeds
from D1.load_dataset import load_dataset
from src.tuning import SEED, get_outer_splits, hash_indices, tune_one_outer_fold
from src.xai import compute_shap_values_fold, run_noise_feature_sanity


def test_v1_no_index_or_duplicate_overlap():
    """V1: Zero train/test index overlap and zero duplicate rows shared between train and test."""
    X, y = load_dataset("D1", drop_duplicates=True)
    assert len(X) == 918
    full_df = pd.concat([X, y], axis=1)
    assert full_df.duplicated().sum() == 0

    splits = get_outer_splits(X, y)
    assert len(splits) == 15
    for tr, te in splits:
        assert set(tr).isdisjoint(set(te))
        tr_hashes = set(pd.util.hash_pandas_object(full_df.iloc[tr], index=False))
        te_hashes = set(pd.util.hash_pandas_object(full_df.iloc[te], index=False))
        assert tr_hashes.isdisjoint(te_hashes), "Duplicate row found across train and test!"


def test_v1_pipeline_statistics_from_train_only():
    """V1: Imputer and scaler statistics must depend ONLY on the training fold."""
    X, y = load_dataset("D1", drop_duplicates=True)
    splits = get_outer_splits(X, y)
    tr, te = splits[0]
    X_tr, y_tr = X.iloc[tr].copy(), y.iloc[tr].copy()
    X_te_clean = X.iloc[te].copy()
    X_te_poisoned = X.iloc[te].copy() + 1e6
    X_te_poisoned["cholesterol"] = 999999.0

    set_all_seeds(SEED)
    pipe_clean = make_enhanced_pipeline(
        PyTorchTabularClassifier(max_epochs=3, random_state=SEED),
        treat_chol_zero=True,
        add_missing_indicator=True,
    )
    pipe_clean.fit(X_tr, y_tr)

    # Expected median of non-zero training cholesterol
    nonzero_chol = X_tr["cholesterol"].replace(0, np.nan).dropna()
    expected_chol_med = float(nonzero_chol.median())
    chol_idx = list(X.columns).index("cholesterol")
    assert np.isclose(pipe_clean.named_steps["imputer"].statistics_[chol_idx], expected_chol_med)

    # Confirm test set values cannot influence fitted transformer stats
    X_tr_chol_zero_replaced = pipe_clean.named_steps["chol_zero"].transform(X_tr)
    X_tr_imp = pipe_clean.named_steps["imputer"].transform(X_tr_chol_zero_replaced)
    assert np.allclose(pipe_clean.named_steps["scaler"].mean_, X_tr_imp.mean(axis=0))
    assert np.allclose(pipe_clean.named_steps["scaler"].scale_, X_tr_imp.std(axis=0, ddof=0))

    # Predictions on untouched rows must not be affected if other test rows were poisoned before transform
    p_clean = pipe_clean.predict_proba(X_te_clean.iloc[:5])
    p_mix = pipe_clean.predict_proba(pd.concat([X_te_clean.iloc[:5], X_te_poisoned.iloc[5:]]))[:5]
    assert np.allclose(p_clean, p_mix)


def test_v2_label_shuffle_sanity():
    """V2: With shuffled training labels, accuracy must fall near majority-class rate (~0.55) and AUC ~0.50."""
    X, y = load_dataset("D1", drop_duplicates=True)
    splits = get_outer_splits(X, y)[:3]
    maj_rate = max(float(y.mean()), float(1.0 - y.mean()))
    rng = np.random.default_rng(SEED)

    models = {
        "PyTorch ANN": lambda: PyTorchTabularClassifier(hidden_dims=(64, 32), max_epochs=40, random_state=SEED),
        "CatBoost": lambda: CatBoostClassifier(iterations=150, verbose=0, random_seed=SEED, thread_count=1),
        "Random Forest": lambda: RandomForestClassifier(150, random_state=SEED, n_jobs=1),
        "LightGBM": lambda: LGBMClassifier(n_estimators=150, random_state=SEED, n_jobs=1, verbose=-1),
        "XGBoost": lambda: XGBClassifier(n_estimators=150, max_depth=3, random_state=SEED, n_jobs=1, verbosity=0),
    }

    for name, fn in models.items():
        accs, aucs = [], []
        for k, (tr, te) in enumerate(splits):
            y_tr_shuf = pd.Series(rng.permutation(y.iloc[tr].to_numpy()), index=y.iloc[tr].index)
            set_all_seeds(SEED)
            pipe = make_enhanced_pipeline(fn(), treat_chol_zero=True, add_missing_indicator=True)
            pipe.fit(X.iloc[tr], y_tr_shuf)
            proba = pipe.predict_proba(X.iloc[te])[:, 1]
            pred = (proba >= 0.5).astype(int)
            accs.append(accuracy_score(y.iloc[te], pred))
            aucs.append(roc_auc_score(y.iloc[te], proba))
        mean_acc = float(np.mean(accs))
        mean_auc = float(np.mean(aucs))
        assert 0.40 <= mean_acc <= maj_rate + 0.10, f"{name} shuffled acc={mean_acc:.3f} suspiciously high!"
        assert 0.35 <= mean_auc <= 0.65, f"{name} shuffled auc={mean_auc:.3f} indicates leakage!"


def test_v5_nested_cv_audit():
    """V5: Same 15 outer splits across models and inner CV strictly inside outer training fold."""
    X, y = load_dataset("D1", drop_duplicates=True)
    eval_splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(X, y))
    tune_splits = get_outer_splits(X, y)
    assert len(eval_splits) == len(tune_splits) == 15
    for (tr1, te1), (tr2, te2) in zip(eval_splits, tune_splits):
        assert np.array_equal(tr1, tr2)
        assert np.array_equal(te1, te2)

    tr0, te0 = tune_splits[0]
    _, _, audit = tune_one_outer_fold(
        X.iloc[tr0], y.iloc[tr0], tr0, te0,
        model_key="Random Forest", sampler_name="tpe", n_trials=2, inner_splits=2, seed=SEED,
    )
    assert audit["inner_disjoint_verified"] is True
    assert audit["outer_split_hash"] == hash_indices(tr0, te0)

    # Check full run param log if present
    log_path = ROOT / "results" / "D1_extended" / "tuning_params_per_fold.csv"
    if log_path.exists():
        df = pd.read_csv(log_path)
        assert df["inner_disjoint_verified"].all()
        for k, grp in df.groupby("split"):
            assert grp["outer_split_hash"].nunique() == 1, f"Split {k} hash mismatch across models!"


def test_v8_xai_additivity_and_noise_sanity():
    """V8: SHAP additivity error < 1e-3 and random noise permutation importance near zero."""
    X, y = load_dataset("D1", drop_duplicates=True)
    tr, te = get_outer_splits(X, y)[0]
    X_tr, y_tr = X.iloc[tr], y.iloc[tr]
    X_te, y_te = X.iloc[te], y.iloc[te]

    ann_p = {
        "arch": "64_32", "activation": "relu", "dropout": 0.2, "weight_decay": 1e-4,
        "use_batch_norm": True, "optimizer": "adamw", "lr": 1e-3, "lr_schedule": "cosine", "batch_size": 32,
    }
    cb_p = {
        "iterations": 200, "depth": 4, "learning_rate": 0.05, "l2_leaf_reg": 3.0,
        "random_strength": 1.0, "subsample": 0.8,
    }
    rf_p = {
        "n_estimators": 150, "max_depth": 8, "min_samples_split": 4, "min_samples_leaf": 2, "max_features": "sqrt",
    }

    from src.tuning import build_estimator_from_params

    for kind, key, p in [("ann", "PyTorch ANN", ann_p), ("catboost", "CatBoost", cb_p), ("rf", "Random Forest", rf_p)]:
        set_all_seeds(SEED)
        pipe = make_enhanced_pipeline(build_estimator_from_params(key, p, seed=SEED), True, True)
        pipe.fit(X_tr, y_tr)
        res = compute_shap_values_fold(
            kind,
            pipe.named_steps["model"],
            pipe[:-1].transform(X_tr),
            pipe[:-1].transform(X_te.iloc[:25]),
            seed=SEED,
            bg_size=30,
            kernel_nsamples=120,
        )
        assert res["additivity_max_err"] < 1e-3, f"{key} additivity err={res['additivity_max_err']}"

    noise_df = run_noise_feature_sanity(X_tr, y_tr, X_te, y_te, ann_p, cb_p, rf_p, seed=SEED)
    assert noise_df["abs_noise_lt_0_02"].all(), f"Noise feature importance too high:\n{noise_df}"


def test_ann_v2_cat_vocab_train_only_and_unk():
    """ANN v2: Categorical vocab is learned strictly on train, unseen categories map to UNK (0), and cat cols stay unscaled."""
    from src.ann_v2 import TabularANNv2Classifier, make_v2_pipeline

    X, y = load_dataset("D1", drop_duplicates=True)
    tr, te = get_outer_splits(X, y)[0]
    X_tr, y_tr = X.iloc[tr].copy(), y.iloc[tr].copy()
    X_te = X.iloc[te].copy()
    # Inject unseen category value in test only
    X_te.iloc[0, 10] = 99

    set_all_seeds(SEED)
    est = TabularANNv2Classifier(
        num_indices=(0, 3, 4, 7, 9),
        cat_indices=(2, 6, 10),
        d_cat_emb=4,
        hidden_dims=(32,),
        max_epochs=10,
        random_state=SEED,
    )
    pipe = make_v2_pipeline(est, cat_indices=(2, 6, 10), treat_chol_zero=True, add_missing_indicator=True)
    pipe.fit(X_tr, y_tr)

    model = pipe.named_steps["model"]
    # Unseen value 99 must not be in train-learned vocab for col 10
    assert 99 not in model.cat_vocabs_[10]
    # Categorical columns must not be scaled by SelectiveStandardScaler
    assert 10 not in pipe.named_steps["scaler"].scale_indices_
    probs = pipe.predict_proba(X_te)
    assert probs.shape == (len(X_te), 2)
    assert np.all(np.isfinite(probs))


def test_ann_v2_label_shuffle_and_reproducibility():
    """ANN v2: Shuffled labels give ~0.50 AUC and identical seeds produce bit-exact probabilities."""
    from src.ann_v2 import TabularANNv2Classifier, make_v2_pipeline

    X, y = load_dataset("D1", drop_duplicates=True)
    splits = get_outer_splits(X, y)[:2]
    rng = np.random.default_rng(SEED)

    aucs = []
    for tr, te in splits:
        y_shuf = pd.Series(rng.permutation(y.iloc[tr].to_numpy()), index=y.iloc[tr].index)
        set_all_seeds(SEED)
        est = TabularANNv2Classifier(
            num_indices=(0, 3, 4, 7, 9),
            cat_indices=(2, 6, 10),
            d_cat_emb=4,
            hidden_dims=(64, 32),
            max_epochs=30,
            random_state=SEED,
        )
        pipe = make_v2_pipeline(est, cat_indices=(2, 6, 10), treat_chol_zero=True, add_missing_indicator=True)
        pipe.fit(X.iloc[tr], y_shuf)
        aucs.append(roc_auc_score(y.iloc[te], pipe.predict_proba(X.iloc[te])[:, 1]))
    assert 0.35 <= float(np.mean(aucs)) <= 0.65

    tr0, te0 = splits[0]
    probs = []
    for _ in range(2):
        set_all_seeds(SEED)
        est = TabularANNv2Classifier(
            num_indices=(0, 3, 4, 7, 9),
            cat_indices=(2, 6, 10),
            d_cat_emb=4,
            hidden_dims=(64, 32),
            max_epochs=25,
            random_state=SEED,
        )
        pipe = make_v2_pipeline(est, cat_indices=(2, 6, 10), treat_chol_zero=True, add_missing_indicator=True)
        pipe.fit(X.iloc[tr0], y.iloc[tr0])
        probs.append(pipe.predict_proba(X.iloc[te0])[:, 1])
    assert np.max(np.abs(probs[0] - probs[1])) == 0.0
