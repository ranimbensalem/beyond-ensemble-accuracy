"""The 15 ensemble models of Mahajan et al. (2024) + our ANN.

This file is SHARED: everybody imports the same models, so the results of
the 8 datasets can be compared. Do not edit it in your dataset folder;
ask for a change instead.

Usage in a notebook:
    from src.models import get_models
    for name, (family, model) in get_models().items():
        ...
"""

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from scipy.special import expit
from xgboost import XGBClassifier

from .models_iram import Dagging, random_subspace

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


def get_models():
    """Return {model name: (family, unfitted model)} for the 16 models.

    TODO: create each model with random_state=SEED.
    """
    raise NotImplementedError("models not written yet")
