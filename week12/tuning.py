"""Hyperparameter tuning: GridSearch vs RandomSearch vs Optuna, with nested CV.

Nested CV = the outer test fold is never seen by the search. The three methods
get the same number of trials and the same inner folds, so the comparison is fair.
Output: results/week12/tuning.csv (one row per outer split) and tuning_params.json
"""
import json
import time

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score)

from week12.common import CONFIG, OUT, SEED, load, model, pipeline, scores, splits

C = CONFIG["tuning"]

# 16 combinations per grid = the common budget.
GRIDS = {
    "CatBoost": {"iterations": [100, 300], "depth": [3, 4, 6, 8], "learning_rate": [0.03, 0.1]},
    "LogitBoost": {"n_estimators": [50, 150], "max_depth": [1, 3], "learning_rate": [0.05, 0.1, 0.3, 0.8]},
    "Random Forest": {"n_estimators": [300], "max_depth": [4, None], "min_samples_leaf": [1, 3, 6, 12],
                      "max_features": ["sqrt", 0.5]},
    "ANN (MLP)": {"hidden_layer_sizes": [(32,), (64, 32)], "alpha": [1e-4, 1e-2],
                  "learning_rate_init": [1e-3, 1e-2], "early_stopping": [True, False]},
}
# (type, low, high) or (type, choices): used by both random search and Optuna.
SPACES = {
    "CatBoost": {"iterations": ("int", 100, 400), "depth": ("int", 3, 8), "learning_rate": ("log", 0.01, 0.3)},
    "LogitBoost": {"n_estimators": ("int", 30, 250), "max_depth": ("int", 1, 4), "learning_rate": ("log", 0.02, 1.0)},
    "Random Forest": {"n_estimators": ("cat", [300]), "max_depth": ("cat", [3, 4, 6, 10, None]),
                      "min_samples_leaf": ("int", 1, 15), "max_features": ("float", 0.1, 0.9)},
    "ANN (MLP)": {"hidden_layer_sizes": ("cat", [(32,), (64,), (64, 32), (128, 64)]), "alpha": ("log", 1e-5, 1.0),
                  "learning_rate_init": ("log", 1e-4, 3e-2), "early_stopping": ("cat", [True, False])},
}


def _scipy_space(name):
    make = {"int": lambda lo, hi: randint(lo, hi + 1), "log": loguniform,
            "float": lambda lo, hi: uniform(lo, hi - lo), "cat": lambda choices: choices}
    return {f"model__{k}": make[t](*a) for k, (t, *a) in SPACES[name].items()}


def _optuna_search(name, X, y, inner):
    def objective(trial):
        p = {}
        for k, (t, *a) in SPACES[name].items():
            if t == "cat":   # Optuna stores the index: tuples are not valid choices
                p[k] = a[0][trial.suggest_categorical(k, list(range(len(a[0]))))]
            elif t == "int":
                p[k] = trial.suggest_int(k, *a)
            else:
                p[k] = trial.suggest_float(k, *a, log=(t == "log"))
        trial.set_user_attr("params", p)
        return cross_val_score(pipeline(model(name).set_params(**p)), X, y, cv=inner,
                               scoring="accuracy", error_score="raise").mean()

    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=6))
    study.optimize(objective, n_trials=C["budget"])
    best = study.best_trial.user_attrs["params"]
    return pipeline(model(name).set_params(**best)).fit(X, y), best, study.best_value


def _run(dataset, name, method, split, tr, te):
    X, y = load(dataset)
    Xtr, ytr = X.iloc[tr], y.iloc[tr]
    inner = StratifiedKFold(C["inner_folds"], shuffle=True, random_state=SEED)
    pipe, best, inner_score = pipeline(model(name)), {}, np.nan
    t0 = time.perf_counter()
    if method == "Default":
        fitted = pipe.fit(Xtr, ytr)
    elif method == "Optuna":
        fitted, best, inner_score = _optuna_search(name, Xtr, ytr, inner)
    else:
        if method == "Grid":
            s = GridSearchCV(pipe, {f"model__{k}": v for k, v in GRIDS[name].items()},
                             cv=inner, scoring="accuracy", error_score="raise")
        else:
            s = RandomizedSearchCV(pipe, _scipy_space(name), n_iter=C["budget"], cv=inner,
                                   scoring="accuracy", random_state=SEED, error_score="raise")
        s.fit(Xtr, ytr)
        fitted, inner_score = s.best_estimator_, s.best_score_
        best = {k.removeprefix("model__"): v for k, v in s.best_params_.items()}
    t = time.perf_counter() - t0
    return dict(dataset=dataset, model=name, method=method, split=split, inner_accuracy=inner_score,
                search_time=t, params=json.dumps(best, default=lambda v: v.item()),
                **scores(fitted, X.iloc[te], y.iloc[te]))


def main():
    jobs = []
    for d in CONFIG["datasets"]:
        for split, (tr, te) in enumerate(splits(*load(d), repeats=C["outer_repeats"])):
            jobs += [delayed(_run)(d, n, m, split, tr, te)
                     for n in C["models"] for m in ("Default", "Grid", "Random", "Optuna")]
    pd.DataFrame(Parallel(-1)(jobs)).to_csv(OUT / "tuning.csv", index=False)


if __name__ == "__main__":
    main()
