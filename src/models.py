"""The 15 ensemble models of Mahajan et al. (2024) + our ANN.

WHAT THIS FILE DOES
-------------------
It creates the 16 models (15 from the paper + 1 ANN) in ONE place.
Everybody in the team imports the models from here, so all 8 datasets are
tested with exactly the same models -> the results can be compared.

HOW TO USE IT (in a notebook)
-----------------------------
    from src.models import get_models
    for name, (family, model) in get_models().items():
        print(name, family)      # e.g. "Random Forest", "Bagging"

WHAT IS AN ENSEMBLE?
--------------------
Instead of trusting ONE model, we combine MANY models (like asking several
doctors instead of one). There are 3 families:
  * Bagging  : many trees learn AT THE SAME TIME on random samples, then vote.
               -> reduces variance (one tree alone is unstable).
  * Boosting : models learn ONE AFTER ANOTHER, each one fixes the mistakes
               of the previous ones. -> reduces bias.
  * Stacking : different models give their answer, then a "boss" model
               (meta-model) learns how to combine them.

Three models do not exist in scikit-learn, so we wrote them ourselves:
  * Dagging          -> DaggingClassifier (below)
  * Random Subspace  -> BaggingClassifier without bootstrap, half of the features
  * LogitBoost       -> LogitBoostClassifier (below)
The paper does not explain exactly what "Classical boosting" and the three
stacking variants are, so our own definitions are written next to each model.
Hyperparameters = sensible default values (no tuning yet, that is Week 12).
"""

# ---------------------------------------------------------------------------
# Imports: we take ready-made tools from libraries
# ---------------------------------------------------------------------------
import numpy as np                                    # fast maths on arrays

# BaseEstimator + ClassifierMixin: the "template" every scikit-learn model follows
# (needed to write our own models). clone = make a fresh, untrained copy of a model.
from sklearn.base import BaseEstimator, ClassifierMixin, clone

# Ready-made ensemble models from scikit-learn
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier)

# Simple (single) models, used inside the stacking models
from sklearn.linear_model import LogisticRegression   # straight-line model, gives probabilities
from sklearn.naive_bayes import GaussianNB            # probability-based model
from sklearn.neighbors import KNeighborsClassifier    # looks at the k most similar patients
from sklearn.svm import SVC                           # Support Vector Machine
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # one decision tree

from sklearn.model_selection import StratifiedKFold   # cuts data into parts, same % of sick in each
from sklearn.neural_network import MLPClassifier      # the neural network (our ANN)

# Boosting models from other libraries (not scikit-learn)
from catboost import CatBoostClassifier               # by Yandex
from lightgbm import LGBMClassifier                   # by Microsoft
from xgboost import XGBClassifier                     # XGBoost library

# Seed = the starting point of the random numbers.
# Same seed -> same random choices -> same results every time we run.
SEED = 42

# ---------------------------------------------------------------------------
# The 16 model names and their family.
# Everybody must use EXACTLY these names in the results files,
# otherwise we cannot merge the team's results later.
# ---------------------------------------------------------------------------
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
    # Our extension (NOT in the paper)
    "ANN (MLP)": "ANN",
}


# ===========================================================================
# MODELS THAT SCIKIT-LEARN DOES NOT HAVE -> we write them ourselves
# ===========================================================================
# Every scikit-learn model has the same 3 functions:
#   fit(X, y)          -> learn from the training data
#   predict_proba(X)   -> give the probability of each class (healthy / sick)
#   predict(X)         -> give the final answer (0 = healthy, 1 = sick)
# Our two models below follow the same rules, so they work like any other model.

class DaggingClassifier(ClassifierMixin, BaseEstimator):
    """Dagging (Ting & Witten, 1997) = "Disjoint aggregating".

    Idea: cut the training data into n_folds parts that do NOT overlap,
    train one tree per part, and average their answers.
    Difference with bagging: bagging takes random samples WITH repetition
    (the same patient can be picked many times, samples overlap);
    dagging gives every patient to exactly ONE tree.
    """

    def __init__(self, estimator=None, n_folds=10, random_state=None):
        self.estimator = estimator          # the base model (a decision tree)
        self.n_folds = n_folds              # how many parts (= how many trees)
        self.random_state = random_state    # seed for the random cutting

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)          # make sure we have plain arrays
        self.classes_ = np.unique(y)                 # the classes we have: [0, 1]
        base = self.estimator if self.estimator is not None else DecisionTreeClassifier()
        # We cannot make more parts than the number of patients in the smallest class
        k = max(2, min(self.n_folds, np.bincount(y).min()))
        # StratifiedKFold cuts the data into k parts, each with the same % of sick patients
        parts = StratifiedKFold(n_splits=k, shuffle=True, random_state=self.random_state)
        # parts.split gives (other rows, rows of this part) for each part.
        # We keep only "idx" = the rows of ONE part, and train a fresh tree on them.
        # -> k trees, each trained on its own separate piece of the data.
        self.estimators_ = [clone(base).fit(X[idx], y[idx]) for _, idx in parts.split(X, y)]
        return self

    def predict_proba(self, X):
        # Ask every tree for its probabilities, then take the AVERAGE (= soft vote)
        return np.mean([e.predict_proba(np.asarray(X)) for e in self.estimators_], axis=0)

    def predict(self, X):
        # Final answer = the class with the highest average probability
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class LogitBoostClassifier(ClassifierMixin, BaseEstimator):
    """LogitBoost for 2 classes (Friedman, Hastie & Tibshirani, 2000).

    Idea: a boosting method (trees one after another) that directly improves
    the logistic-regression loss. At each round:
      1. p = the probability of "sick" that the model currently gives
      2. w = p(1-p)            -> weight: patients the model is UNSURE about count more
      3. z = (y - p) / w       -> "how wrong are we" for each patient
      4. fit a small tree to predict z (using the weights w)
      5. add this tree to the model: F <- F + 0.5 * learning_rate * tree(x)
    """

    def __init__(self, n_estimators=100, learning_rate=0.5, max_depth=1, random_state=None):
        self.n_estimators = n_estimators    # number of rounds (= number of trees)
        self.learning_rate = learning_rate  # how big each correction step is
        self.max_depth = max_depth          # depth 1 = a "stump" (a tree with one question)
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        y01 = (y == self.classes_[1]).astype(float)   # 1.0 for sick, 0.0 for healthy
        F = np.zeros(len(y))                          # the score of each patient, starts at 0
        self.estimators_ = []                         # the list of trees we build
        for _ in range(self.n_estimators):
            p = 1.0 / (1.0 + np.exp(-2.0 * F))        # turn the score F into a probability
            w = np.clip(p * (1 - p), 1e-6, None)      # weights (never exactly 0, to avoid /0)
            z = np.clip((y01 - p) / w, -4, 4)         # the error to fix (clipped to avoid huge values)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=self.random_state)
            tree.fit(X, z, sample_weight=w)           # the tree learns the error
            F += 0.5 * self.learning_rate * tree.predict(X)  # correct the scores
            self.estimators_.append(tree)             # keep the tree
        return self

    def decision_function(self, X):
        # Final score = the sum of the answers of all trees
        X = np.asarray(X, dtype=float)
        return sum(0.5 * self.learning_rate * t.predict(X) for t in self.estimators_)

    def predict_proba(self, X):
        # Turn the score into a probability of being sick (between 0 and 1)
        p1 = 1.0 / (1.0 + np.exp(-2.0 * self.decision_function(X)))
        return np.column_stack([1 - p1, p1])         # [P(healthy), P(sick)]

    def predict(self, X):
        # Sick if the probability of sick is at least 50%
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


# ===========================================================================
# The "base learners" used inside the stacking models
# ===========================================================================
def _simple_learners():
    """5 simple, single models (used by Classical Stacking).
    Each one is a (short name, model) pair."""
    return [
        ("dt", DecisionTreeClassifier(max_depth=5, random_state=SEED)),  # a small tree
        ("knn", KNeighborsClassifier(n_neighbors=7)),    # vote of the 7 most similar patients
        ("svm", SVC(probability=True, random_state=SEED)),  # probability=True: needed for stacking
        ("nb", GaussianNB()),                            # Naive Bayes
        ("lr", LogisticRegression(max_iter=2000)),       # logistic regression
    ]


def _ensemble_learners():
    """4 strong ensemble models (used by Two-Level Stacking)."""
    return [
        ("rf", RandomForestClassifier(n_estimators=200, random_state=SEED)),
        ("et", ExtraTreesClassifier(n_estimators=200, random_state=SEED)),
        ("xgb", XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                              eval_metric="logloss", random_state=SEED, n_jobs=1)),
        ("lgbm", LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=SEED,
                                verbose=-1, n_jobs=1)),
    ]


def _meta():
    """The "boss" model of stacking: it receives the probabilities given by the
    base models and learns how much to trust each of them."""
    return LogisticRegression(max_iter=2000)


# ===========================================================================
# THE 16 MODELS
# ===========================================================================
def get_models():
    """Return a dictionary {model name: (family, untrained model)} for the 16 models.

    The models are NOT trained here: they are only created ("empty").
    They are trained later, in src/evaluate.py, on each training split.
    """
    # Stacking needs its own internal cross-validation:
    # the boss model must learn from predictions the base models made on data
    # they did NOT see during their own training (otherwise the boss trusts
    # models that just memorised the data).
    inner_cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    models = {
        # ------------------------ Bagging family ------------------------
        # 100 decision trees, each trained on a random sample of patients
        # (drawn WITH repetition = bootstrap), then they vote.
        "Classical Bagging": BaggingClassifier(n_estimators=100, random_state=SEED),

        # ONE single decision tree (the reference: what we get without an ensemble)
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),

        # 10 trees, each on its own separate piece of the data (see class above)
        "Dagging": DaggingClassifier(DecisionTreeClassifier(random_state=SEED),
                                     n_folds=10, random_state=SEED),

        # 300 trees; bootstrap samples + at each split a tree only looks at a
        # random subset of features, and picks the BEST threshold among them
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),

        # 300 trees like Random Forest but the split thresholds are chosen at
        # RANDOM -> even more randomness, faster, less variance
        "Extra Trees": ExtraTreesClassifier(n_estimators=300, random_state=SEED),

        # 100 trees: bootstrap=False -> each tree sees ALL patients,
        # max_features=0.5 -> but only a random HALF of the features
        "Random Subspace": BaggingClassifier(n_estimators=100, bootstrap=False,
                                             max_features=0.5, random_state=SEED),

        # ------------------------ Boosting family -----------------------
        # "Classical boosting" = Gradient Boosting (Friedman): each new tree
        # learns the errors left by the previous trees
        "Classical Boosting": GradientBoostingClassifier(random_state=SEED),

        # AdaBoost: after each tree, the misclassified patients get a bigger
        # weight, so the next tree focuses on them. 200 rounds.
        "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=SEED),

        # CatBoost: gradient boosting with symmetric trees. verbose=0 = no printing,
        # allow_writing_files=False = do not create a catboost_info folder
        "CatBoost": CatBoostClassifier(iterations=300, verbose=0, random_seed=SEED,
                                       thread_count=1, allow_writing_files=False),

        # XGBoost: fast, regularised gradient boosting. 300 trees of depth 3,
        # learning_rate=0.1 = each tree corrects 10% of the remaining error
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.1,
                                 eval_metric="logloss", random_state=SEED, n_jobs=1),

        # LightGBM: very fast gradient boosting (trees grow leaf by leaf)
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=SEED,
                                   verbose=-1, n_jobs=1),

        # LogitBoost: our own version (see class above), 100 rounds
        "LogitBoost": LogitBoostClassifier(n_estimators=100, random_state=SEED),

        # ------------------------ Stacking family -----------------------
        # Classical: the 5 simple models -> logistic regression (boss)
        "Classical Stacking": StackingClassifier(_simple_learners(), _meta(), cv=inner_cv),

        # Two-level: the 4 strong ensemble models -> logistic regression (boss)
        "Two-Level Stacking": StackingClassifier(_ensemble_learners(), _meta(), cv=inner_cv),

        # Multi-level: level 1 = the two stacks above (each one is already a stack),
        # level 2 = a final logistic regression combines the two stacks
        "Multi-Level Stacking": StackingClassifier(
            [("simple_stack", StackingClassifier(_simple_learners(), _meta(), cv=inner_cv)),
             ("ensemble_stack", StackingClassifier(_ensemble_learners(), _meta(), cv=inner_cv))],
            _meta(), cv=inner_cv),

        # ------------------ Our extension: the ANN ----------------------
        # MLP = Multi-Layer Perceptron = a simple neural network:
        #   inputs (the features) -> 64 neurons -> 32 neurons -> P(sick)
        # alpha=1e-3        : small penalty that keeps the weights small (less overfitting)
        # early_stopping    : keeps 10% of the training data aside and STOPS training
        #                     when the score on it stops improving (less overfitting)
        # max_iter=1000     : at most 1000 passes over the data
        "ANN (MLP)": MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                                   max_iter=1000, random_state=SEED),
    }
    # Add the family to each model: {name: (family, model)}
    return {name: (MODEL_NAMES[name], model) for name, model in models.items()}
