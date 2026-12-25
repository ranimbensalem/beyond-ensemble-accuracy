"""The 15 ensemble models of Mahajan et al. (2024) + our ANN.

This file is SHARED: everybody imports the same models, so the results of
the 8 datasets can be compared. Do not edit it in your dataset folder;
ask for a change instead.

Usage in a notebook:
    from src.models import get_models
    for name, (family, model) in get_models().items():
        ...
"""

SEED = 42

# Fixed model names: use exactly these in results.csv so the merge works.
MODEL_NAMES = {
    # Bagging family
    "Classical Bagging": "Bagging",
    "Decision Tree": "Bagging",
    "Dagging": "Bagging",
    "Random Forest": "Bagging",
    "Extra Trees": "Bagging",
    "Random Subspace": "Bagging",
    # Boosting family
    "Classical Boosting": "Boosting",
    "AdaBoost": "Boosting",
    "CatBoost": "Boosting",
    "XGBoost": "Boosting",
    "LightGBM": "Boosting",
    "LogitBoost": "Boosting",
    # Stacking family
    "Classical Stacking": "Stacking",
    "Two-Level Stacking": "Stacking",
    "Multi-Level Stacking": "Stacking",
    # Our extension
    "ANN (MLP)": "ANN",
}


# ---------------------------------------------------------------------------
# Salah: AdaBoost + 3 stacking variants
# The paper does not define the stacking variants; these are OUR definitions.
# Base models use 100 trees (not 300) to keep the nested stacking affordable.
# Scaling is NOT done here: it comes from the Pipeline (make_pipeline).
# ---------------------------------------------------------------------------
from sklearn.ensemble import (AdaBoostClassifier, StackingClassifier,
                              RandomForestClassifier, ExtraTreesClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def build_adaboost():
    return AdaBoostClassifier(n_estimators=200, random_state=SEED)


def _meta_learner():
    return LogisticRegression(max_iter=1000, random_state=SEED)


def _simple_base_models():
    return [
        ("tree", DecisionTreeClassifier(random_state=SEED)),
        ("knn", KNeighborsClassifier()),
        ("svm", SVC(probability=True, random_state=SEED)),
        ("nb", GaussianNB()),
        ("lr", LogisticRegression(max_iter=1000, random_state=SEED)),
    ]


def _ensemble_base_models():
    return [
        ("rf", RandomForestClassifier(n_estimators=100, random_state=SEED)),
        ("et", ExtraTreesClassifier(n_estimators=100, random_state=SEED)),
        ("xgb", XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                              random_state=SEED, verbosity=0)),
        ("lgbm", LGBMClassifier(n_estimators=100, learning_rate=0.05,
                                random_state=SEED, verbose=-1)),
    ]


def build_classical_stacking():
    """Simple models -> logistic regression (out-of-fold, cv=5)."""
    return StackingClassifier(_simple_base_models(), final_estimator=_meta_learner(),
                              cv=5, stack_method="predict_proba")


def build_two_level_stacking():
    """Ensemble models -> logistic regression (out-of-fold, cv=5)."""
    return StackingClassifier(_ensemble_base_models(), final_estimator=_meta_learner(),
                              cv=5, stack_method="predict_proba")


def build_multi_level_stacking():
    """The two stacks above are level 1; a final logistic regression combines them."""
    return StackingClassifier(
        [("classical", build_classical_stacking()),
         ("two_level", build_two_level_stacking())],
        final_estimator=_meta_learner(), cv=5, stack_method="predict_proba")


def get_models():
    """Return {model name: (family, unfitted model)} for the 16 models.

    TODO: create each model with random_state=SEED.
    """
    raise NotImplementedError("models not written yet")
