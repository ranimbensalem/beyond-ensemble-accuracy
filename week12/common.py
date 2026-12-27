"""Shared helpers of the week-12 experiments (datasets, splits, paired test)."""
import json
import os
import warnings
from pathlib import Path

# One thread per model: the experiments already run in parallel, one per core.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("PYTHONWARNINGS", "ignore")   # also silences the joblib workers

import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

from src.data_houssemL import load_d10, load_d10_patients, load_d11
from src.evaluate import make_preprocessor
from src.models import get_models

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs" / "week12_houssemL.json").read_text())
SEED = CONFIG["seed"]
OUT = ROOT / "results" / "week12"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def load(dataset, version="clean"):
    """Return X, y.

    clean   D10: one row per patient (238). D11: exact duplicates removed (1146).
    exact   exact duplicates removed, the team's strict protocol (D10: 319 rows)
    all     every labelled row of the file
    """
    if dataset == "D10" and version == "clean":
        X, y, _ = load_d10_patients()
    else:
        loader = {"D10": load_d10, "D11": load_d11}[dataset]
        X, y = loader(remove_duplicates=(version != "all"), verbose=False)
    X.columns = [str(c) for c in X.columns]
    return X.reset_index(drop=True), y.reset_index(drop=True)


def model(name):
    """A fresh, untrained copy of one of the 16 team models."""
    return clone(get_models()[name][1])


def pipeline(estimator):
    return Pipeline([("prep", make_preprocessor()), ("model", estimator)])


def splits(X, y, repeats=None):
    """The splits of the strict protocol, so every experiment is paired with it."""
    cv = RepeatedStratifiedKFold(n_splits=CONFIG["folds"], random_state=SEED,
                                 n_repeats=repeats or CONFIG["repeats"])
    return list(cv.split(X, y))


def scores(fitted, X, y):
    pred = fitted.predict(X)
    return dict(accuracy=accuracy_score(y, pred), recall=recall_score(y, pred),
                f1=f1_score(y, pred), roc_auc=roc_auc_score(y, fitted.predict_proba(X)[:, 1]))


def corrected_ttest(a, b, folds=None):
    """Nadeau & Bengio (2003) paired test for repeated k-fold scores.

    The training sets of the folds overlap, so the usual paired t-test is too
    optimistic. The variance is multiplied by (1/n + n_test/n_train).
    Returns (mean difference a - b, p-value).
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    n, k = len(d), folds or CONFIG["folds"]
    var = d.var(ddof=1)
    if var == 0:
        return d.mean(), 1.0
    t = d.mean() / np.sqrt(var * (1 / n + 1 / (k - 1)))
    return d.mean(), 2 * stats.t.sf(abs(t), n - 1)
