"""Evaluation used by everybody (same cleaning, same tests, same metrics, same CSV).

WHAT THIS FILE DOES
-------------------
It takes a dataset (X = features, y = 1 sick / 0 healthy), trains the 16
models of src/models.py and measures how good they are.

We test in TWO ways (= two "protocols"):

  strict      OUR way (the honest one):
              1. remove duplicate rows BEFORE anything else
              2. fill missing values + scale INSIDE a Pipeline
                 (computed on the training part only -> no leakage)
              3. 5-fold cross-validation repeated 3 times = 15 tests per model
                 -> we report the mean +/- std

  paperlike   a COPY of the paper's way:
              1. duplicates kept
              2. fill missing values + scale on the WHOLE dataset before
                 splitting (= leakage: the test data influences the training)
              3. ONE split: 80% train / 20% test
                 (the paper does not give the ratio; 80/20 is our assumption)

Comparing the two shows how much the paper's way changes the scores.

HOW TO USE IT (in a notebook)
-----------------------------
    from src.evaluate import evaluate, save_results
    strict = evaluate(X, y, dataset='D6', protocol='strict')
    save_results(strict, '../results/D6.csv')
"""
import time        # to measure how long training takes
import warnings    # to hide warning messages during the run

import numpy as np
import pandas as pd

from sklearn.base import clone   # makes a fresh, untrained copy of a model

# ColumnTransformer: apply different cleaning to different columns
# make_column_selector: pick columns by type (numbers / text)
from sklearn.compose import ColumnTransformer, make_column_selector

from sklearn.impute import SimpleImputer   # fills missing values

# The metrics (how we measure the quality of a model)
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)

# RepeatedStratifiedKFold: the 5 folds x 3 repeats
# cross_validate: trains + tests a model on every fold automatically
# train_test_split: one simple 80/20 split
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split

# Pipeline: chains "cleaning -> model" so the cleaning is learned on the
# training part only
from sklearn.pipeline import Pipeline, make_pipeline

# StandardScaler: puts each number column on the same scale (mean 0, std 1)
# OneHotEncoder: turns a text column ("Male"/"Female") into 0/1 columns
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.models import get_models   # our 16 models

SEED = 42   # same seed everywhere -> same results every run

# Every results file has exactly these 13 columns, in this order.
# Same columns for the whole team -> we can merge all CSVs later.
COLUMNS = [
    "dataset", "model", "family", "protocol", "split",
    "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
    "fit_time", "train_accuracy",
]

# The metrics computed on each test split.
#   accuracy  : % of correct answers
#   precision : when the model says "sick", how often is it right?
#   recall    : out of all sick patients, how many did the model find?
#   f1        : balance between precision and recall
#   roc_auc   : can the model separate sick from healthy? (0.5 = random, 1 = perfect)
#   pr_auc    : like roc_auc but better for imbalanced data ("average precision")
SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),  # 0 instead of an error if no "sick" predicted
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


# ===========================================================================
# DATA CLEANING
# ===========================================================================
def make_preprocessor():
    """The cleaning steps, applied column by column:
      * number columns : fill missing values with the MEDIAN, then scale (mean 0, std 1)
      * text columns   : fill missing values with the MOST FREQUENT value,
                         then one-hot encode ("Female" -> [1, 0], "Male" -> [0, 1])
    Nothing is computed here yet: the median, mean and std are learned later,
    when .fit() is called on the TRAINING data.
    """
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    return ColumnTransformer([
        ("num", num, make_column_selector(dtype_include=np.number)),   # all number columns
        ("cat", cat, make_column_selector(dtype_exclude=np.number)),   # all text columns
    ])


def remove_duplicates(X, y):
    """Remove the rows that are exactly identical (same features AND same label).
    Why: if the same patient is twice in the data, one copy can land in the
    training set and the other in the test set -> the model has already "seen"
    the test patient -> the score is too optimistic (leakage).
    """
    # Put X and y side by side in one table, so we compare the full rows
    full = pd.concat([X.reset_index(drop=True), y.reset_index(drop=True).rename("_y")], axis=1)
    keep = ~full.duplicated()          # True for the first copy, False for repeated copies
    return X[keep.values].reset_index(drop=True), y[keep.values].reset_index(drop=True)


# ===========================================================================
# PROTOCOL 1: STRICT (our way)
# ===========================================================================
def _strict(X, y, model):
    # 1. Remove duplicates BEFORE any split
    X, y = remove_duplicates(X, y)
    pipe = Pipeline([("prep", make_preprocessor()), ("model", clone(model))])
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    out = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, return_train_score=True,
                         n_jobs=-1, error_score="raise")

    # Turn the output into one row per split
    rows = []
    for i in range(len(out["fit_time"])):
        row = {m: out[f"test_{m}"][i] for m in SCORING}      # the 6 test metrics
        row.update(split=i, fit_time=out["fit_time"][i],     # split number, training time
                   train_accuracy=out["train_accuracy"][i])  # accuracy on the training part
        rows.append(row)
    return rows


# ===========================================================================
# PROTOCOL 2: PAPER-LIKE (a copy of the paper's way)
# ===========================================================================
def _paperlike(X, y, model):
    # Duplicates are NOT removed.
    # Cleaning is learned on ALL the rows BEFORE splitting -> leakage on purpose,
    # to imitate what the paper most likely did.
    Xt = make_preprocessor().fit_transform(X)

    # ONE split: 80% train, 20% test, same % of sick in both (stratify=y)
    Xtr, Xte, ytr, yte = train_test_split(Xt, y, test_size=0.2, stratify=y, random_state=SEED)

    m = clone(model)                       # fresh, untrained copy of the model
    t0 = time.perf_counter()               # start the timer
    m.fit(Xtr, ytr)                        # train
    fit_time = time.perf_counter() - t0    # training time in seconds

    proba = m.predict_proba(Xte)[:, 1]     # probability of "sick" for each test patient
    pred = (proba >= 0.5).astype(int)      # sick if probability >= 50%

    # Compute the same metrics as the strict protocol; split=0 because there is only one
    return [dict(split=0, accuracy=accuracy_score(yte, pred),
                 precision=precision_score(yte, pred, zero_division=0),
                 recall=recall_score(yte, pred), f1=f1_score(yte, pred),
                 roc_auc=roc_auc_score(yte, proba), pr_auc=average_precision_score(yte, proba),
                 fit_time=fit_time, train_accuracy=accuracy_score(ytr, m.predict(Xtr)))]


# ===========================================================================
# MAIN FUNCTION: run all the models on one dataset
# ===========================================================================
def evaluate(X, y, dataset, protocol="strict", models=None, verbose=True):
    """Run the models on one dataset and return a table with the 13 COLUMNS.

    X        : DataFrame of features
    y        : Series, 1 = sick, 0 = healthy
    dataset  : the dataset name written in the results, e.g. "D6"
    protocol : "strict" or "paperlike"
    models   : optional list of model names to run (default: all 16)
    verbose  : print one line per model while it runs
    """
    warnings.filterwarnings("ignore")                      
    run = _strict if protocol == "strict" else _paperlike   # choose the protocol
    all_rows = []
    for name, (family, model) in get_models().items():      # loop over the 16 models
        if models is not None and name not in models:
            continue                                        # skip models not asked for
        t0 = time.perf_counter()
        rows = run(X, y, model)                             # 15 rows (strict) or 1 row (paperlike)
        for r in rows:                                      # add the labels to each row
            r.update(dataset=dataset, model=name, family=family, protocol=protocol)
        all_rows += rows
        if verbose:                                         # progress message
            acc = np.mean([r["accuracy"] for r in rows])
            print(f"{protocol:9} {name:22} accuracy={acc:.3f}  ({time.perf_counter() - t0:.0f}s)",
                  flush=True)
    return pd.DataFrame(all_rows)[COLUMNS]                  # one table, columns in the fixed order


def save_results(df, path):
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df[COLUMNS].to_csv(path, index=False)


# ===========================================================================
# IRAM'S FUNCTIONS (used by D2/D4 notebooks and src/run_iram.py)
# Same rules as above: duplicates removed, cleaning inside a Pipeline,
# 5 folds x 3 repeats for strict; one 80/20 split for paper-like.
# ===========================================================================
from sklearn.base import clone as _clone
from src.data import load_dataset, DATASETS
# renamed on import: "make_pipeline" is already the scikit-learn function above
from src.data import make_pipeline as _prep_and_model


def _row(est, Xtr, ytr, Xte, yte, fit_time):
    p = est.predict_proba(Xte)[:, 1]
    pred = est.predict(Xte)
    return dict(accuracy=accuracy_score(yte, pred),
                precision=precision_score(yte, pred, zero_division=0),
                recall=recall_score(yte, pred, zero_division=0),
                f1=f1_score(yte, pred, zero_division=0),
                roc_auc=roc_auc_score(yte, p), pr_auc=average_precision_score(yte, p),
                fit_time=fit_time, train_accuracy=accuracy_score(ytr, est.predict(Xtr)))


def evaluate_strict(name, family, model, dataset, X, y):
    """No duplicates, Pipeline inside each fold, 5x3 repeated stratified CV = 15 splits."""
    rows = []
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    for i, (tr, te) in enumerate(cv.split(X, y)):
        est = _prep_and_model(_clone(model))
        t = time.time(); est.fit(X.iloc[tr], y.iloc[tr]); ft = time.time() - t
        rows.append(dict(dataset=dataset, model=name, family=family, protocol="strict", split=i,
                         **_row(est, X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], ft)))
    return rows


def evaluate_paper_like(name, family, model, dataset, X, y):
    """Duplicates kept, scaling on the WHOLE dataset, one 80/20 split (what the paper seems to do)."""
    Xt = make_preprocessor().fit_transform(X)
    Xtr, Xte, ytr, yte = train_test_split(Xt, y, test_size=0.2, stratify=y, random_state=SEED)
    est = _clone(model)
    t = time.time(); est.fit(Xtr, ytr); ft = time.time() - t
    return [dict(dataset=dataset, model=name, family=family, protocol="paperlike", split=0,
                 **_row(est, Xtr, ytr, Xte, yte, ft))]


def run_all(models, out_csv, datasets=DATASETS, protocols=("strict", "paperlike")):
    """models = {"Model name": ("Family", sklearn_estimator)}"""
    warnings.filterwarnings("ignore")
    rows = []
    for d in datasets:
        try:
            data = {"strict": load_dataset(d, dedup=True), "paperlike": load_dataset(d, dedup=False)}
        except FileNotFoundError as e:
            print(f"[skip] {d}: {e}"); continue
        for name, (family, model) in models.items():
            for proto in protocols:
                X, y = data[proto]
                f = evaluate_strict if proto == "strict" else evaluate_paper_like
                rows += f(name, family, model, d, X, y)
            r = pd.DataFrame(rows)
            m = r[(r.dataset == d) & (r.model == name) & (r.protocol == "strict")].accuracy
            print(f"{d:4s} {name:16s} strict acc = {m.mean():.3f} +- {m.std():.3f}")
        pd.DataFrame(rows)[COLUMNS].to_csv(out_csv, index=False)   # save after every dataset
    df = pd.DataFrame(rows)[COLUMNS]
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(df)} rows -> {out_csv}")
    return df
