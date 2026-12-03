"""Evaluation for D10/D11 (Houssem Langar), following the team rules R5-R10.

Reuses COLUMNS and save_results() from the shared src/evaluate.py.

Protocols
---------
strict    (R5) duplicates already removed by the loader,
          Pipeline([preprocessor, model]) refitted on each training fold
          (imputer + scaler fitted on the train fold only, R4),
          RepeatedStratifiedKFold(5, 3, random_state=42) = 15 splits.
paperlike (R6) duplicates kept, preprocessor (imputation + scaling) fitted
          on the WHOLE dataset, one stratified 80/20 split.
          NOTE: this protocol deliberately reproduces the paper's leaks
          (duplicates + preprocessing leakage): that is the RQ1 contrast.
"""

import time
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
)

from src.evaluate import COLUMNS, save_results  # shared (R10)
from src.models import get_models

SEED = 42


def make_preprocessor(X):
    """ColumnTransformer for R4: numeric -> median imputer + scaler,
    text -> most_frequent imputer + OneHotEncoder(handle_unknown=ignore).

    Returned UNFITTED: inside a Pipeline it is fitted on the train only.
    """
    num = list(X.select_dtypes(include=["number"]).columns)
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), cat),
    ])


def _row(dataset, name, family, protocol, split, model, X_tr, y_tr, X_te, y_te, t_fit):
    """Compute the R7 metrics for ONE fitted model on ONE split."""
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    pos = 1  # 1 = disease (R2)
    return {
        "dataset": dataset, "model": name, "family": family,
        "protocol": protocol, "split": split,
        "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred, pos_label=pos, zero_division=0),
        "recall": recall_score(y_te, pred, pos_label=pos),
        "f1": f1_score(y_te, pred, pos_label=pos),
        "roc_auc": roc_auc_score(y_te, proba),
        "pr_auc": average_precision_score(y_te, proba),
        "fit_time": t_fit,
        "train_accuracy": accuracy_score(y_tr, model.predict(X_tr)),
    }


def evaluate_strict(X, y, dataset, models):
    """R5: RepeatedStratifiedKFold(5, 3), 15 splits per model."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    rows = []
    for name, (family, base) in models.items():
        for split, (tr, te) in enumerate(cv.split(X, y)):
            pipe = Pipeline([("prep", make_preprocessor(X)), ("model", clone(base))])
            t0 = time.perf_counter()
            pipe.fit(X.iloc[tr] if hasattr(X, "iloc") else X[tr], y.iloc[tr])
            t_fit = time.perf_counter() - t0
            rows.append(_row(dataset, name, family, "strict", split, pipe,
                             X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], t_fit))
    return pd.DataFrame(rows)


def evaluate_paperlike(X, y, dataset, models):
    """R6: duplicates kept (loader), preprocessing on the whole dataset
    (leak), one stratified 80/20 split, split column = 0."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    # preprocessing fitted on the FULL dataset = paper's (leaky) choice
    prep = make_preprocessor(X).fit(X)
    X_tr_p, X_te_p = prep.transform(X_tr), prep.transform(X_te)
    # X_tr_p / X_te_p are numpy arrays; models fitted on the transformed data
    rows = []
    for name, (family, base) in models.items():
        model = clone(base)
        t0 = time.perf_counter()
        model.fit(X_tr_p, y_tr)
        t_fit = time.perf_counter() - t0
        proba = model.predict_proba(X_te_p)[:, 1]
        pred = model.predict(X_te_p)
        pos = 1
        rows.append({
            "dataset": dataset, "model": name, "family": family,
            "protocol": "paper-like", "split": 0,
            "accuracy": accuracy_score(y_te, pred),
            "precision": precision_score(y_te, pred, pos_label=pos, zero_division=0),
            "recall": recall_score(y_te, pred, pos_label=pos),
            "f1": f1_score(y_te, pred, pos_label=pos),
            "roc_auc": roc_auc_score(y_te, proba),
            "pr_auc": average_precision_score(y_te, proba),
            "fit_time": t_fit,
            "train_accuracy": accuracy_score(y_tr, model.predict(X_tr_p)),
        })
    return pd.DataFrame(rows)


def evaluate(X, y, dataset, protocol="both", models=None):
    """Run the models on one dataset, both protocols by default.

    models: dict {name: (family, model)}; defaults to get_models()
    (only the models that exist in src/models.py).
    """
    if models is None:
        models = get_models()
    frames = []
    if protocol in ("both", "strict"):
        frames.append(evaluate_strict(X, y, dataset, models))
    if protocol in ("both", "paper-like"):
        frames.append(evaluate_paperlike(X, y, dataset, models))
    return pd.concat(frames, ignore_index=True)


def append_results(df, path):
    """Append df to the CSV, replacing any previous rows of the same dataset
    (so the notebook can be re-run without duplicating lines)."""
    dataset = df["dataset"].iloc[0]
    try:
        old = pd.read_csv(path)
        old = old[old["dataset"] != dataset]
    except FileNotFoundError:
        old = None
    out = pd.concat([old, df[COLUMNS]], ignore_index=True)
    save_results(out, path)
    return out
