"""Configurable sklearn-compatible PyTorch ANN and domain preprocessing (Rules R1, R2)."""
from __future__ import annotations

import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from scipy.special import expit

SEED = 42


def set_all_seeds(seed: int = SEED) -> None:
    """Set Python, NumPy, and PyTorch seeds deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


class CholesterolZeroTransformer(BaseEstimator, TransformerMixin):
    """Replace hidden zero cholesterol values with NaN and optionally add a missing indicator.

    Must be placed inside a sklearn Pipeline before SimpleImputer so that the
    imputation statistic (median of non-zero cholesterol) is computed on the
    training fold only (Rule R2).
    """

    def __init__(
        self,
        col_name: str = "cholesterol",
        col_idx: int = 4,
        add_indicator: bool = True,
        handle_resting_bp: bool = False,
        bp_col_name: str = "resting bp s",
        bp_col_idx: int = 3,
    ):
        self.col_name = col_name
        self.col_idx = col_idx
        self.add_indicator = add_indicator
        self.handle_resting_bp = handle_resting_bp
        self.bp_col_name = bp_col_name
        self.bp_col_idx = bp_col_idx

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            self.chol_idx_ = list(X.columns).index(self.col_name) if self.col_name in X.columns else self.col_idx
            self.bp_idx_ = list(X.columns).index(self.bp_col_name) if self.bp_col_name in X.columns else self.bp_col_idx
            self.n_features_in_ = X.shape[1]
        else:
            arr = np.asarray(X)
            self.n_features_in_ = arr.shape[1]
            self.chol_idx_ = self.col_idx
            self.bp_idx_ = self.bp_col_idx
        return self

    def transform(self, X):
        is_df = isinstance(X, pd.DataFrame)
        arr = X.to_numpy(dtype=float, copy=True) if is_df else np.asarray(X, dtype=float).copy()
        chol_zero = (arr[:, self.chol_idx_] == 0.0) | np.isnan(arr[:, self.chol_idx_])
        arr[arr[:, self.chol_idx_] == 0.0, self.chol_idx_] = np.nan
        if self.handle_resting_bp:
            arr[arr[:, self.bp_idx_] == 0.0, self.bp_idx_] = np.nan
        if self.add_indicator:
            ind = chol_zero.astype(float).reshape(-1, 1)
            arr = np.hstack([arr, ind])
        return arr

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            if hasattr(self, "feature_names_in_"):
                names = list(self.feature_names_in_)
            else:
                names = [f"x{i}" for i in range(self.n_features_in_)]
        else:
            names = list(input_features)
        if self.add_indicator:
            names = names + [f"{self.col_name}_missing"]
        return np.asarray(names, dtype=object)


def make_enhanced_pipeline(
    model,
    treat_chol_zero: bool = True,
    add_missing_indicator: bool = True,
    scale: bool = True,
):
    """Build a leakage-free Pipeline with optional cholesterol=0 handling."""
    steps = []
    if treat_chol_zero:
        steps.append(("chol_zero", CholesterolZeroTransformer(add_indicator=add_missing_indicator)))
    steps.append(("imputer", SimpleImputer(strategy="median")))
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def _get_activation(name: str) -> nn.Module:
    mapping = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
        "leaky_relu": lambda: nn.LeakyReLU(0.1),
        "tanh": nn.Tanh,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported activation: {name}")
    cls_or_fn = mapping[name]
    return cls_or_fn()


class _MLPNet(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_dims: tuple[int, ...],
        activation: str,
        dropout: float,
        use_batch_norm: bool,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev, int(h)))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(int(h)))
            layers.append(_get_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(float(dropout)))
            prev = int(h)
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PyTorchTabularClassifier(BaseEstimator, ClassifierMixin):
    """Sklearn-compatible, cloneable PyTorch MLP for binary tabular classification.

    Early stopping uses an internal stratified split of the training fold only,
    so the outer test fold is never touched (Rules R2, R3).
    """

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (64, 32),
        activation: str = "relu",
        dropout: float = 0.2,
        weight_decay: float = 1e-4,
        use_batch_norm: bool = True,
        optimizer: str = "adamw",
        lr: float = 1e-3,
        lr_schedule: str = "cosine",
        batch_size: int = 32,
        max_epochs: int = 150,
        early_stopping: bool = True,
        val_frac: float = 0.15,
        patience: int = 15,
        min_delta: float = 1e-4,
        random_state: int = SEED,
    ):
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.use_batch_norm = use_batch_norm
        self.optimizer = optimizer
        self.lr = lr
        self.lr_schedule = lr_schedule
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.early_stopping = early_stopping
        self.val_frac = val_frac
        self.patience = patience
        self.min_delta = min_delta
        self.random_state = random_state

    def _build_optimizer(self, net: nn.Module):
        if self.optimizer == "adam":
            return torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        if self.optimizer == "adamw":
            return torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        raise ValueError(f"Unsupported optimizer: {self.optimizer}")

    def _build_scheduler(self, opt):
        if self.lr_schedule == "none":
            return None
        if self.lr_schedule == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.max_epochs))
        if self.lr_schedule == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
        raise ValueError(f"Unsupported lr_schedule: {self.lr_schedule}")

    def fit(self, X, y):
        torch.set_num_threads(1)
        set_all_seeds(int(self.random_state))

        X_arr = np.asarray(X, dtype=np.float32)
        y_raw = np.asarray(y)
        self.classes_ = np.unique(y_raw)
        if len(self.classes_) != 2:
            raise ValueError(f"Binary classification expected, got classes={self.classes_}")
        y_bin = (y_raw == self.classes_[1]).astype(np.float32)
        self.n_features_in_ = X_arr.shape[1]

        if self.early_stopping and self.val_frac > 0.0 and len(y_bin) >= 20:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=self.val_frac, random_state=int(self.random_state))
            tr_idx, val_idx = next(sss.split(X_arr, y_bin))
            X_tr, y_tr = X_arr[tr_idx], y_bin[tr_idx]
            X_val, y_val = X_arr[val_idx], y_bin[val_idx]
        else:
            X_tr, y_tr = X_arr, y_bin
            X_val, y_val = None, None

        dims = tuple(int(h) for h in self.hidden_dims)
        net = _MLPNet(
            in_features=self.n_features_in_,
            hidden_dims=dims,
            activation=self.activation,
            dropout=float(self.dropout),
            use_batch_norm=bool(self.use_batch_norm),
        )
        opt = self._build_optimizer(net)
        sched = self._build_scheduler(opt)
        criterion = nn.BCEWithLogitsLoss()

        gen = torch.Generator()
        gen.manual_seed(int(self.random_state))
        ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        bs = min(int(self.batch_size), len(X_tr))
        drop_last = bool(self.use_batch_norm and len(X_tr) > bs and (len(X_tr) % bs == 1))
        loader = DataLoader(ds, batch_size=max(2, bs), shuffle=True, generator=gen, drop_last=drop_last)

        best_loss = float("inf")
        best_state = copy.deepcopy(net.state_dict())
        wait = 0
        self.best_epoch_ = 0

        if X_val is not None:
            X_val_t = torch.from_numpy(X_val)
            y_val_t = torch.from_numpy(y_val)

        for epoch in range(1, int(self.max_epochs) + 1):
            net.train()
            train_loss_sum = 0.0
            n_seen = 0
            for xb, yb in loader:
                if self.use_batch_norm and xb.shape[0] < 2:
                    continue
                opt.zero_grad()
                logits = net(xb)
                loss = criterion(logits, yb)
                loss.backward()
                opt.step()
                train_loss_sum += float(loss.item()) * xb.shape[0]
                n_seen += xb.shape[0]

            if X_val is not None:
                net.eval()
                with torch.no_grad():
                    val_logits = net(X_val_t)
                    val_loss = float(criterion(val_logits, y_val_t).item())
                monitored = val_loss
            else:
                monitored = train_loss_sum / max(1, n_seen)

            if sched is not None:
                if self.lr_schedule == "plateau":
                    sched.step(monitored)
                else:
                    sched.step()

            if monitored < best_loss - float(self.min_delta):
                best_loss = monitored
                best_state = copy.deepcopy(net.state_dict())
                self.best_epoch_ = epoch
                wait = 0
            else:
                wait += 1
                if self.early_stopping and wait >= int(self.patience):
                    break

        net.load_state_dict(best_state)
        net.eval()
        self.model_ = net
        return self

    def predict_logits(self, X) -> np.ndarray:
        self.model_.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        with torch.no_grad():
            logits = self.model_(torch.from_numpy(X_arr)).cpu().numpy()
        return logits.astype(np.float64)

    def predict_proba(self, X) -> np.ndarray:
        logits = self.predict_logits(X)
        p = expit(logits)
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class SeedEnsembleANN(BaseEstimator, ClassifierMixin):
    """Ensemble of multiple PyTorchTabularClassifier instances with distinct seeds.

    All seed models are trained strictly on the same training fold and their
    predicted probabilities are averaged.
    """

    def __init__(
        self,
        n_seeds: int = 5,
        hidden_dims: tuple[int, ...] = (64, 32),
        activation: str = "relu",
        dropout: float = 0.2,
        weight_decay: float = 1e-4,
        use_batch_norm: bool = True,
        optimizer: str = "adamw",
        lr: float = 1e-3,
        lr_schedule: str = "cosine",
        batch_size: int = 32,
        max_epochs: int = 150,
        early_stopping: bool = True,
        val_frac: float = 0.15,
        patience: int = 15,
        min_delta: float = 1e-4,
        random_state: int = SEED,
    ):
        self.n_seeds = n_seeds
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.use_batch_norm = use_batch_norm
        self.optimizer = optimizer
        self.lr = lr
        self.lr_schedule = lr_schedule
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.early_stopping = early_stopping
        self.val_frac = val_frac
        self.patience = patience
        self.min_delta = min_delta
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.n_features_in_ = np.asarray(X).shape[1]
        self.estimators_ = []
        for i in range(int(self.n_seeds)):
            est = PyTorchTabularClassifier(
                hidden_dims=self.hidden_dims,
                activation=self.activation,
                dropout=self.dropout,
                weight_decay=self.weight_decay,
                use_batch_norm=self.use_batch_norm,
                optimizer=self.optimizer,
                lr=self.lr,
                lr_schedule=self.lr_schedule,
                batch_size=self.batch_size,
                max_epochs=self.max_epochs,
                early_stopping=self.early_stopping,
                val_frac=self.val_frac,
                patience=self.patience,
                min_delta=self.min_delta,
                random_state=int(self.random_state) + i * 101,
            )
            est.fit(X, y)
            self.estimators_.append(est)
        return self

    def predict_proba(self, X) -> np.ndarray:
        probs = [est.predict_proba(X) for est in self.estimators_]
        return np.mean(probs, axis=0)

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
