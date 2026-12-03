"""Shared evaluation harness (rules R4-R10). Everybody can reuse run_all()."""
import time, warnings
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from .data import load_dataset, make_pipeline, make_preprocessor, DATASETS

SEED = 42
COLUMNS = ["dataset", "model", "family", "protocol", "split", "accuracy", "precision",
           "recall", "f1", "roc_auc", "pr_auc", "fit_time", "train_accuracy"]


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
        est = make_pipeline(clone(model))
        t = time.time(); est.fit(X.iloc[tr], y.iloc[tr]); ft = time.time() - t
        rows.append(dict(dataset=dataset, model=name, family=family, protocol="strict", split=i,
                         **_row(est, X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], ft)))
    return rows


def evaluate_paper_like(name, family, model, dataset, X, y):
    """Duplicates kept, scaling on the WHOLE dataset, one 80/20 split (what the paper seems to do)."""
    Xt = make_preprocessor().fit_transform(X)
    Xtr, Xte, ytr, yte = train_test_split(Xt, y, test_size=0.2, stratify=y, random_state=SEED)
    est = clone(model)
    t = time.time(); est.fit(Xtr, ytr); ft = time.time() - t
    return [dict(dataset=dataset, model=name, family=family, protocol="paper_like", split=0,
                 **_row(est, Xtr, ytr, Xte, yte, ft))]


def run_all(models, out_csv, datasets=DATASETS, protocols=("strict", "paper_like")):
    """models = {"Model name": ("Family", sklearn_estimator)}"""
    warnings.filterwarnings("ignore")
    rows = []
    for d in datasets:
        try:
            data = {"strict": load_dataset(d, dedup=True), "paper_like": load_dataset(d, dedup=False)}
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
