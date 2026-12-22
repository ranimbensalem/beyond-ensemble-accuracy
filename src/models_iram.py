"""Random Subspace and Dagging (Iram)."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier


def random_subspace(seed=42):
    # all rows (bootstrap=False), random 50% of the features for every tree
    return BaggingClassifier(estimator=DecisionTreeClassifier(random_state=seed), n_estimators=100,
                             bootstrap=False, max_features=0.5, random_state=seed)


class Dagging(ClassifierMixin, BaseEstimator):
    """Disjoint aggregating: split the training data into n_chunks disjoint stratified
    chunks, train one tree per chunk, average the predicted probabilities."""
    def __init__(self, n_chunks=10, random_state=42):
        self.n_chunks = n_chunks
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        skf = StratifiedKFold(self.n_chunks, shuffle=True, random_state=self.random_state)
        self.estimators_ = []
        for _, chunk in skf.split(X, y):          # the 'test' parts are disjoint chunks
            tree = DecisionTreeClassifier(random_state=self.random_state)
            self.estimators_.append(tree.fit(X[chunk], y[chunk]))
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        P = np.zeros((len(X), len(self.classes_)))
        for t in self.estimators_:
            P[:, np.searchsorted(self.classes_, t.classes_)] += t.predict_proba(X)
        return P / len(self.estimators_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
