"""Model improvements, each one compared with its own baseline on the same 15 splits.

  ANN inside stacking     does an MLP add useful diversity to the base models?
  CatBoost variants       native text columns, ordered boosting, class weights
  CatBoost without RegularMedicine   is this D10 feature a consequence of the disease?
  LogitBoost variants     team version (stumps) vs first version (depth 3, no shrinkage)

Outputs: results/week12/improvements.csv and improvements_tests.csv
"""
import pandas as pd
from catboost import CatBoostClassifier
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import StackingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.logitboost_houssemL import LogitBoost
from src.models import _ensemble_learners, _meta, _simple_learners
from week12.common import (CONFIG, OUT, SEED, corrected_ttest, load, model, pipeline, scores, splits)


class NativeCatBoost(ClassifierMixin, BaseEstimator):
    """CatBoost on the raw table: it handles text columns and missing numbers itself."""

    def __init__(self, boosting_type="Plain", auto_class_weights=None):
        self.boosting_type = boosting_type
        self.auto_class_weights = auto_class_weights

    def _prepare(self, X):
        text = list(X.select_dtypes(exclude="number").columns)
        return X.assign(**{c: X[c].astype(object).where(X[c].notna(), "missing").astype(str) for c in text}), text

    def fit(self, X, y):
        X, text = self._prepare(X)
        self.model_ = CatBoostClassifier(
            iterations=300, verbose=0, random_seed=SEED, thread_count=1, allow_writing_files=False,
            cat_features=text, boosting_type=self.boosting_type,
            auto_class_weights=self.auto_class_weights).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(self._prepare(X)[0])

    def predict_proba(self, X):
        return self.model_.predict_proba(self._prepare(X)[0])


def _stack(learners):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return pipeline(StackingClassifier(learners, _meta(), cv=cv))


def candidates(dataset):
    """{name: (untrained model, name of its baseline or None)}"""
    mlp = [("mlp", model("ANN (MLP)"))]
    # tuning switched early stopping off in 59 searches out of 60 (tuning.csv)
    mlp_long = model("ANN (MLP)").set_params(early_stopping=False)
    out = {
        "ANN alone": (pipeline(model("ANN (MLP)")), None),
        "ANN without early stopping": (pipeline(clone(mlp_long)), "ANN alone"),
        "Classical Stacking": (_stack(_simple_learners()), None),
        "Classical Stacking + ANN": (_stack(_simple_learners() + mlp), "Classical Stacking"),
        "Classical Stacking + ANN without early stopping": (
            _stack(_simple_learners() + [("mlp", clone(mlp_long))]), "Classical Stacking"),
        "Two-Level Stacking": (_stack(_ensemble_learners()), None),
        "Two-Level Stacking + ANN": (_stack(_ensemble_learners() + mlp), "Two-Level Stacking"),
        "Two-Level Stacking + ANN without early stopping": (
            _stack(_ensemble_learners() + [("mlp", clone(mlp_long))]), "Two-Level Stacking"),
        "CatBoost": (pipeline(model("CatBoost")), None),
        "CatBoost ordered": (pipeline(model("CatBoost").set_params(boosting_type="Ordered")), "CatBoost"),
        "CatBoost class weights": (pipeline(model("CatBoost").set_params(auto_class_weights="Balanced")), "CatBoost"),
        "LogitBoost": (pipeline(model("LogitBoost")), None),
        "LogitBoost depth 3, no shrinkage": (pipeline(LogitBoost(random_state=SEED)), "LogitBoost"),
    }
    if dataset == "D10":   # D11 has no text column
        out["CatBoost native text"] = (NativeCatBoost(), "CatBoost")
        out["CatBoost native text + ordered"] = (NativeCatBoost("Ordered"), "CatBoost")
        # taking medicine every day can be a CONSEQUENCE of the diagnosis (target leakage)
        drop = FunctionTransformer(pd.DataFrame.drop, kw_args={"columns": ["RegularMedicine"]})
        out["CatBoost without RegularMedicine"] = (Pipeline([("drop", drop), *pipeline(model("CatBoost")).steps]), "CatBoost")
    return out


def _run(dataset, name, split, tr, te):
    X, y = load(dataset)
    m = candidates(dataset)[name][0].fit(X.iloc[tr], y.iloc[tr])
    return dict(dataset=dataset, model=name, split=split,
                train_accuracy=(m.predict(X.iloc[tr]) == y.iloc[tr]).mean(), **scores(m, X.iloc[te], y.iloc[te]))


def main():
    jobs = [delayed(_run)(d, n, s, tr, te) for d in CONFIG["datasets"]
            for s, (tr, te) in enumerate(splits(*load(d))) for n in candidates(d)]
    res = pd.DataFrame(Parallel(-1)(jobs))
    res.to_csv(OUT / "improvements.csv", index=False)
    tests = []
    for d in CONFIG["datasets"]:
        r = res[res.dataset == d]
        for name, (_, base) in candidates(d).items():
            if base is None:
                continue
            for metric in ("accuracy", "recall", "f1", "roc_auc"):
                a, b = (r[r.model == m].sort_values("split")[metric].values for m in (name, base))
                diff, p = corrected_ttest(a, b)
                tests.append(dict(dataset=d, model=name, baseline=base, metric=metric, difference=diff, p_value=p))
    pd.DataFrame(tests).to_csv(OUT / "improvements_tests.csv", index=False)


if __name__ == "__main__":
    main()
