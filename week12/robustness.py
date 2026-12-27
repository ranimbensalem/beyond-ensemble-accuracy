"""Robustness of 7 models to three problems of real medical data.

  noise    the TEST features are disturbed: + N(0, level * std) on numbers, and
           a text answer is replaced by a random one with probability `level`/2
  missing  a share of the TEST cells is erased (then imputed by the Pipeline)
  labels   a share of the TRAINING labels is flipped (wrong diagnoses)

Models are trained on clean data for "noise" and "missing".
Output: results/week12/robustness.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from week12.common import CONFIG, OUT, SEED, load, model, pipeline, scores, splits

C = CONFIG["robustness"]


def add_noise(X, train, level, rng):
    X = X.copy()
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c] + rng.normal(0, level * train[c].std(), len(X))
        else:
            hit = rng.random(len(X)) < level / 2
            X.loc[hit, c] = rng.choice(train[c].dropna().unique(), hit.sum())
    return X


def erase(X, level, rng):
    return X.mask(rng.random(X.shape) < level)


def _run(dataset, name, split, tr, te):
    X, y = load(dataset)
    Xtr, ytr, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
    X_float = {c: float for c in X.select_dtypes("number")}   # noise turns integers into decimals
    Xtr, Xte = Xtr.astype(X_float), Xte.astype(X_float)
    tag = dict(dataset=dataset, model=name, split=split)
    clean = pipeline(model(name)).fit(Xtr, ytr)
    base = scores(clean, Xte, yte)
    rows = [dict(tag, problem=p, level=0.0, **base) for p in ("noise", "missing", "labels")]
    for level in C["noise"]:
        rng = np.random.default_rng([SEED, split])   # same disturbance for every model
        rows.append(dict(tag, problem="noise", level=level,
                         **scores(clean, add_noise(Xte, Xtr, level, rng), yte)))
    for level in C["missing"]:
        rng = np.random.default_rng([SEED, split])
        rows.append(dict(tag, problem="missing", level=level, **scores(clean, erase(Xte, level, rng), yte)))
    for level in C["label_noise"]:
        rng = np.random.default_rng([SEED, split])
        flip = rng.random(len(ytr)) < level
        noisy = pipeline(model(name)).fit(Xtr, ytr.where(~flip, 1 - ytr))
        rows.append(dict(tag, problem="labels", level=level, **scores(noisy, Xte, yte)))
    return rows


def main():
    jobs = [delayed(_run)(d, n, s, tr, te) for d in CONFIG["datasets"]
            for s, (tr, te) in enumerate(splits(*load(d))) for n in C["models"]]
    rows = [r for part in Parallel(-1)(jobs) for r in part]
    pd.DataFrame(rows).to_csv(OUT / "robustness.csv", index=False)


if __name__ == "__main__":
    main()
