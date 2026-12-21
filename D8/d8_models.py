"""The models used in the D8 notebooks (Salah): AdaBoost + 3 stacking variants.

The paper does not define the stacking variants; these are OUR definitions.
Base models use 100 trees, so the settings are not the same as in src/models.py.
Scaling is NOT done here: it comes from the Pipeline (make_pipeline).
"""
from sklearn.ensemble import (AdaBoostClassifier, StackingClassifier,
                              RandomForestClassifier, ExtraTreesClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SEED = 42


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
