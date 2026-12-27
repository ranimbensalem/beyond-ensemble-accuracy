"""Research contribution: how much accuracy do duplicate rows create?

D10 is really 238 patients written 4 times, with small changes between copies
(see load_d10_patients), so removing EXACT duplicates is not enough.

Outputs (results/week12/):
  d10_copies.csv            the columns that change between the 4 copies of a patient
  leakage_designs.csv       D10/D11: rows kept x way of splitting x cleaning
                            inside or outside the Pipeline
  leakage_patients.csv      the 16 models on the 238 patients of D10 (strict protocol)
  leakage_dose.csv          D11 with a growing share of artificial copies
  leakage_single_split.csv  100 different 80/20 splits of the paper-like protocol

"exposure" = share of test rows with a copy (same patient) in the training set.
Our prediction of the inflated accuracy, with no free parameter:
    leaky accuracy ~ exposure * train accuracy + (1 - exposure) * strict accuracy
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src.data_houssemL import load_d10_patients
from src.evaluate import evaluate, make_preprocessor
from week12.common import CONFIG, OUT, SEED, load, model, pipeline, scores, splits

C = CONFIG["leakage"]


def row_groups(X):
    """Same number = identical features. All the copies of a patient share it."""
    return X.fillna("missing").astype(str).groupby(list(X.columns), sort=False).ngroup().values


def group_splits(X, y, groups, repeats):
    """Copies of a row always stay on the same side of the split."""
    out = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(CONFIG["folds"], shuffle=True, random_state=SEED + r)
        out += list(cv.split(X, y, groups))
    return out


def _fit(X, y, groups, tr, te, name, tags, clean_all=False):
    """clean_all=True: imputer and scaler learned on all rows (the leak of R6)."""
    if clean_all:
        Xt = make_preprocessor().fit_transform(X)
        m = model(name).fit(Xt[tr], y.iloc[tr])
        Xtr, Xte = Xt[tr], Xt[te]
    else:
        m = pipeline(model(name)).fit(X.iloc[tr], y.iloc[tr])
        Xtr, Xte = X.iloc[tr], X.iloc[te]
    return dict(tags, model=name, exposure=np.isin(groups[te], groups[tr]).mean(),
                train_accuracy=accuracy_score(y.iloc[tr], m.predict(Xtr)),
                **scores(m, Xte, y.iloc[te]))


def copies_table():
    """Which columns change between the 4 copies of each D10 patient?"""
    _, _, df = load_d10_patients()
    rows = []
    for c in df.columns.drop(["patient", "block"]):
        t = df.pivot(index="patient", columns="block", values=c).astype(object)
        t = t.where(t.notna(), "missing")
        changed = t[t.nunique(axis=1) > 1]
        rows.append(dict(column=c, patients_changed=len(changed),
                         missing_in_a_copy=int((changed == "missing").any(axis=1).sum())))
    return pd.DataFrame(rows).sort_values("patients_changed", ascending=False)


def _versions(dataset):
    """{rows kept: (X, y, patient number of each row)}"""
    if dataset == "D11":
        out = {v: load("D11", v) for v in ("all", "clean")}
        return {v: (X, y, row_groups(X)) for v, (X, y) in out.items()}
    full = load_d10_patients()[2]
    full = full[full.Diabetic.notna()].reset_index(drop=True)
    y = (full.Diabetic == "yes").astype(int)
    X = full.drop(columns=["Diabetic", "patient", "block"])
    first = ~X.assign(y=y).duplicated()
    Xc, yc = load("D10")
    return {"all": (X, y, full.patient.values),
            "exact": (X[first].reset_index(drop=True), y[first].reset_index(drop=True), full.patient.values[first]),
            "clean": (Xc, yc, np.arange(len(yc)))}


def designs():
    jobs = []
    for d in CONFIG["datasets"]:
        for rows, (X, y, g) in _versions(d).items():
            todo = [("random", splits(X, y), False), ("random", splits(X, y), True)]
            if rows != "clean":
                todo.append(("grouped", group_splits(X, y, g, CONFIG["repeats"]), False))
            for cv, sp, clean_all in todo:
                for s, (tr, te) in enumerate(sp):
                    tags = dict(dataset=d, rows=rows, cv=cv, split=s,
                                cleaning="all rows" if clean_all else "train only")
                    jobs += [delayed(_fit)(X, y, g, tr, te, n, tags, clean_all) for n in C["models"]]
    return pd.DataFrame(Parallel(-1)(jobs))


def dose():
    """D11 is almost free of duplicates: we add copies and watch the score rise."""
    X0, y0 = load("D11")
    jobs = []
    for share in C["duplicate_shares"]:
        for seed in range(CONFIG["repeats"]):
            rng = np.random.default_rng(SEED + seed)
            extra = rng.integers(0, len(X0), round(share / (1 - share) * len(X0)))
            idx = np.concatenate([np.arange(len(X0)), extra])
            X, y = X0.iloc[idx].reset_index(drop=True), y0.iloc[idx].reset_index(drop=True)
            g = row_groups(X)
            naive = splits(X, y, CONFIG["repeats"])[seed * CONFIG["folds"]:(seed + 1) * CONFIG["folds"]]
            for cv, sp in [("random", naive), ("grouped", group_splits(X, y, g, 1))]:
                for s, (tr, te) in enumerate(sp):
                    tags = dict(share=share, seed=seed, cv=cv, split=s)
                    jobs += [delayed(_fit)(X, y, g, tr, te, n, tags) for n in C["models"]]
    return pd.DataFrame(Parallel(-1)(jobs))


def single_split():
    """The paper-like protocol uses ONE split. What if its seed was another one?"""
    jobs = []
    for d in CONFIG["datasets"]:
        X, y = load(d, "all")
        g = row_groups(X)
        for seed in range(C["single_split_seeds"]):
            tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
            jobs += [delayed(_fit)(X, y, g, tr, te, n, dict(dataset=d, seed=seed), True)
                     for n in C["single_split_models"]]
    return pd.DataFrame(Parallel(-1)(jobs))


def add_prediction(df, strict, keys=("model",)):
    """Add the accuracy predicted by the exposure formula to a table of means."""
    ref = strict.groupby(list(keys))[["accuracy", "train_accuracy"]].mean()
    ref.columns = ["strict_accuracy", "strict_train_accuracy"]
    df = df.join(ref, on=list(keys))
    df["predicted"] = (df.exposure * df.strict_train_accuracy
                       + (1 - df.exposure) * df.strict_accuracy)
    return df


def main():
    copies_table().to_csv(OUT / "d10_copies.csv", index=False)
    designs().to_csv(OUT / "leakage_designs.csv", index=False)
    evaluate(*load("D10"), dataset="D10", protocol="strict", verbose=False).to_csv(
        OUT / "leakage_patients.csv", index=False)
    dose().to_csv(OUT / "leakage_dose.csv", index=False)
    single_split().to_csv(OUT / "leakage_single_split.csv", index=False)


if __name__ == "__main__":
    main()
