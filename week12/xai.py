"""Explain CatBoost on D10 and D11 with three methods, and check that they agree.

  SHAP         share of each feature in each prediction (TreeSHAP, exact for trees)
  Permutation  accuracy lost when one column of the test set is shuffled
  LIME         a small linear model around one patient

Everything is computed on TEST folds of one 5-fold CV (each patient explained once).
Outputs (results/week12/):
  xai_importance.csv   SHAP, permutation and LIME importance per feature
  xai_agreement.csv    rank correlation between methods, folds and protocols
  xai_errors_Dx.csv     every patient: true label, prediction, features (error analysis)
  xai_shap_values.npz  SHAP values, for the figures
"""
import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from week12.common import CONFIG, OUT, SEED, load, model, pipeline, splits

C = CONFIG["xai"]


def original_columns(prep, columns):
    """For each column after one-hot encoding, the position of its original feature."""
    pos = []
    for name in prep.get_feature_names_out():
        name = name.split("__", 1)[1]
        # longest match: "Stress_always" -> "Stress"
        pos.append(max((c for c in columns if name == c or name.startswith(c + "_")), key=len))
    return np.array([list(columns).index(c) for c in pos])


def merge_onehot(values, pos, n):
    """SHAP values add up, so the columns of one text feature can be summed."""
    out = np.zeros((len(values), n))
    for j, p in enumerate(pos):
        out[:, p] += values[:, j]
    return out


def shap_values(pipe, X):
    prep, m = pipe[0], pipe[1]
    values = shap.TreeExplainer(m).shap_values(prep.transform(X))
    return merge_onehot(np.asarray(values), original_columns(prep, X.columns), X.shape[1])


def lime_values(pipe, Xtr, Xte, rows):
    prep, m = pipe[0], pipe[1]
    Ztr, Zte = prep.transform(Xtr), prep.transform(Xte)
    onehot = [i for i, n in enumerate(prep.get_feature_names_out()) if n.startswith("cat__")]
    ex = LimeTabularExplainer(Ztr, categorical_features=onehot, discretize_continuous=False,
                              random_state=SEED, mode="classification")
    out = np.zeros((len(rows), Ztr.shape[1]))
    for i, r in enumerate(rows):
        e = ex.explain_instance(Zte[r], m.predict_proba, num_features=Ztr.shape[1], num_samples=2000)
        for j, w in e.as_map()[1]:
            # one-hot columns: LIME's variable is already "same value as this patient"
            out[i, j] = w if j in onehot else w * (Zte[r, j] - Ztr[:, j].mean())
    return merge_onehot(out, original_columns(prep, Xtr.columns), Xtr.shape[1])


def _fold(dataset, k, tr, te):
    X, y = load(dataset)
    Xtr, Xte = X.iloc[tr], X.iloc[te]
    pipe = pipeline(model("CatBoost")).fit(Xtr, y.iloc[tr])
    sv = shap_values(pipe, Xte)
    perm = permutation_importance(pipe, Xte, y.iloc[te], scoring="accuracy", random_state=SEED,
                                  n_repeats=C["permutation_repeats"]).importances_mean
    rows = np.random.default_rng(SEED + k).choice(len(te), C["lime_patients"] // CONFIG["folds"], replace=False)
    lv = lime_values(pipe, Xtr, Xte, rows)
    return dict(te=te, shap=sv, perm=perm, lime=lv, lime_rows=rows, proba=pipe.predict_proba(Xte)[:, 1])


def leaky_importance(dataset):
    """Same model and method, but with duplicates kept: does the explanation change?"""
    X, y = load(dataset, "all")

    def one(tr, te):
        pipe = pipeline(model("CatBoost")).fit(X.iloc[tr], y.iloc[tr])
        return np.abs(shap_values(pipe, X.iloc[te])).mean(0)
    return np.mean(Parallel(-1)(delayed(one)(tr, te) for tr, te in splits(X, y, 1)), axis=0)


def main():
    importance, agreement, arrays = [], [], {}
    for d in CONFIG["datasets"]:
        X, y = load(d)
        folds = Parallel(-1)(delayed(_fold)(d, k, tr, te) for k, (tr, te) in enumerate(splits(X, y, 1)))
        sv, proba = np.zeros(X.shape), np.zeros(len(X))
        for f in folds:
            sv[f["te"]], proba[f["te"]] = f["shap"], f["proba"]
        per_fold = np.array([np.abs(f["shap"]).mean(0) for f in folds])
        perm = np.mean([f["perm"] for f in folds], axis=0)
        lime = np.concatenate([f["lime"] for f in folds])
        lime_shap = np.concatenate([f["shap"][f["lime_rows"]] for f in folds])
        leaky = leaky_importance(d)
        importance.append(pd.DataFrame(dict(
            dataset=d, feature=X.columns, shap=np.abs(sv).mean(0), shap_std_folds=per_fold.std(0),
            permutation=perm, lime=np.abs(lime).mean(0), shap_with_duplicates=leaky)))

        def rho(a, b):
            return spearmanr(a, b)[0]
        pairs = [rho(per_fold[i], per_fold[j]) for i in range(len(folds)) for j in range(i)]
        top3 = [len(set(np.argsort(-abs(a))[:3]) & set(np.argsort(-abs(b))[:3])) / 3
                for a, b in zip(lime, lime_shap)]
        agreement += [
            dict(dataset=d, comparison="SHAP: stability between folds (Spearman)", value=np.mean(pairs)),
            dict(dataset=d, comparison="SHAP vs permutation (Spearman)", value=rho(np.abs(sv).mean(0), perm)),
            dict(dataset=d, comparison="SHAP vs LIME, global (Spearman)",
                 value=rho(np.abs(lime_shap).mean(0), np.abs(lime).mean(0))),
            dict(dataset=d, comparison="SHAP vs LIME, per patient (mean Spearman)",
                 value=np.mean([rho(abs(a), abs(b)) for a, b in zip(lime, lime_shap)])),
            dict(dataset=d, comparison="SHAP vs LIME, per patient (shared top-3 features)", value=np.mean(top3)),
            dict(dataset=d, comparison="SHAP: strict vs duplicates kept (Spearman)",
                 value=rho(np.abs(sv).mean(0), leaky)),
        ]
        X.assign(dataset=d, true=y, probability=proba, predicted=(proba >= 0.5).astype(int)).to_csv(
            OUT / f"xai_errors_{d}.csv", index=False)
        arrays[f"{d}_shap"] = sv
    pd.concat(importance).to_csv(OUT / "xai_importance.csv", index=False)
    pd.DataFrame(agreement).to_csv(OUT / "xai_agreement.csv", index=False)
    np.savez_compressed(OUT / "xai_shap_values.npz", **arrays)


if __name__ == "__main__":
    main()
