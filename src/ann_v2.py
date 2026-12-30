"""Enhanced Tabular ANN v2 architectures and embeddings (non-destructive, separate from src/ann.py).

All transformers and modules fit strictly on training data (no test leakage).
"""
from __future__ import annotations

import copy
import math
import numpy as np
import torch
import torch.nn as nn
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.ann import SEED, CholesterolZeroTransformer, _get_activation, set_all_seeds


class SelectiveStandardScaler(BaseEstimator, TransformerMixin):
    """StandardScaler that scales all columns EXCEPT skip_indices (e.g. categorical IDs)."""

    def __init__(self, skip_indices: tuple[int, ...] = ()):
        self.skip_indices = skip_indices

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        skip = set(int(i) for i in self.skip_indices)
        self.scale_indices_ = [i for i in range(self.n_features_in_) if i not in skip]
        self.scaler_ = StandardScaler()
        if self.scale_indices_:
            self.scaler_.fit(arr[:, self.scale_indices_])
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float).copy()
        if self.scale_indices_:
            arr[:, self.scale_indices_] = self.scaler_.transform(arr[:, self.scale_indices_])
        return arr


def make_v2_pipeline(
    model,
    cat_indices: tuple[int, ...] = (),
    treat_chol_zero: bool = True,
    add_missing_indicator: bool = True,
):
    """Build leakage-free v2 pipeline preserving raw integer values for cat_indices."""
    steps = []
    if treat_chol_zero:
        steps.append(("chol_zero", CholesterolZeroTransformer(add_indicator=add_missing_indicator)))
    steps.append(("imputer", SimpleImputer(strategy="median")))
    if cat_indices:
        steps.append(("scaler", SelectiveStandardScaler(skip_indices=cat_indices)))
    else:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


class PiecewiseLinearEmbedding(nn.Module):
    """Per-feature Piecewise-Linear Encoding (Gorishniy et al., 2022) + Linear + SiLU."""

    def __init__(self, bin_edges_list: list[np.ndarray], d_emb: int = 8):
        super().__init__()
        self.n_num = len(bin_edges_list)
        self.d_emb = d_emb
        self.max_bins = max(max(1, len(e) - 1) for e in bin_edges_list)

        # Store padded bin edges and valid bin counts as buffers
        edges_pad = np.zeros((self.n_num, self.max_bins + 1), dtype=np.float32)
        n_bins = np.zeros(self.n_num, dtype=np.int64)
        for j, e in enumerate(bin_edges_list):
            b = max(1, len(e) - 1)
            n_bins[j] = b
            edges_pad[j, : b + 1] = e.astype(np.float32)
            if b + 1 < self.max_bins + 1:
                edges_pad[j, b + 1 :] = e[-1]

        self.register_buffer("edges", torch.from_numpy(edges_pad))
        self.register_buffer("n_bins", torch.from_numpy(n_bins))
        self.proj = nn.ModuleList([nn.Linear(self.max_bins, d_emb) for _ in range(self.n_num)])
        self.act = nn.SiLU()

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        # x_num: (B, n_num)
        embs = []
        for j in range(self.n_num):
            b = int(self.n_bins[j].item())
            e = self.edges[j, : b + 1]  # (b+1,)
            xj = x_num[:, j : j + 1]  # (B, 1)
            widths = torch.clamp(e[1:] - e[:-1], min=1e-6)  # (b,)
            # PLE: clamp((x - e_t) / (e_{t+1} - e_t), 0, 1)
            ple = torch.clamp((xj - e[:-1].unsqueeze(0)) / widths.unsqueeze(0), 0.0, 1.0)
            if b < self.max_bins:
                pad = torch.zeros(x_num.shape[0], self.max_bins - b, device=x_num.device, dtype=x_num.dtype)
                ple = torch.cat([ple, pad], dim=1)
            embs.append(self.act(self.proj[j](ple)))
        return torch.cat(embs, dim=1)


class PeriodicEmbedding(nn.Module):
    """Per-feature Periodic (sin/cos) Embedding (Gorishniy et al., 2022) + Linear + SiLU."""

    def __init__(self, n_num: int, n_freqs: int = 8, sigma: float = 0.1, d_emb: int = 8):
        super().__init__()
        self.n_num = n_num
        self.freqs = nn.Parameter(torch.randn(n_num, n_freqs) * sigma)
        self.proj = nn.ModuleList([nn.Linear(2 * n_freqs, d_emb) for _ in range(n_num)])
        self.act = nn.SiLU()

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        # x_num: (B, n_num)
        embs = []
        for j in range(self.n_num):
            v = 2.0 * math.pi * x_num[:, j : j + 1] * self.freqs[j].unsqueeze(0)  # (B, n_freqs)
            sc = torch.cat([torch.sin(v), torch.cos(v)], dim=1)  # (B, 2*n_freqs)
            embs.append(self.act(self.proj[j](sc)))
        return torch.cat(embs, dim=1)


def _compute_ple_bins(X_num: np.ndarray, n_bins: int = 16) -> list[np.ndarray]:
    """Compute quantile bin edges strictly on training array X_num."""
    edges_list = []
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    for j in range(X_num.shape[1]):
        col = X_num[:, j]
        edges = np.unique(np.quantile(col, qs))
        if len(edges) < 2:
            edges = np.array([col.min() - 1e-3, col.max() + 1e-3], dtype=np.float32)
        edges_list.append(edges.astype(np.float32))
    return edges_list


class TabularANNv2Net(nn.Module):
    """Modular Tabular ANN supporting numerical and/or categorical embeddings."""

    def __init__(
        self,
        n_total_features: int,
        num_indices: list[int],
        other_indices: list[int],
        num_emb_type: str = "none",
        ple_edges: list[np.ndarray] | None = None,
        n_freqs: int = 8,
        sigma: float = 0.1,
        d_num_emb: int = 8,
        cat_indices: list[int] | None = None,
        cat_vocab_sizes: list[int] | None = None,
        d_cat_emb: int = 4,
        hidden_dims: tuple[int, ...] = (64, 32),
        activation: str = "silu",
        dropout: float = 0.2,
        use_batch_norm: bool = True,
    ):
        super().__init__()
        self.num_indices = num_indices
        self.other_indices = other_indices
        self.num_emb_type = num_emb_type
        self.cat_indices = cat_indices or []

        if self.cat_indices:
            assert cat_vocab_sizes is not None
            self.cat_embs = nn.ModuleList(
                [nn.Embedding(v_size, d_cat_emb) for v_size in cat_vocab_sizes]
            )
            self.cont_indices = [i for i in range(n_total_features) if i not in self.cat_indices]
            cat_dim = len(self.cat_indices) * d_cat_emb
        else:
            self.cat_embs = None
            self.cont_indices = list(range(n_total_features))
            cat_dim = 0

        if num_emb_type == "none":
            self.num_emb = None
            cont_dim = len(self.cont_indices)
        elif num_emb_type == "ple":
            assert ple_edges is not None
            self.num_emb = PiecewiseLinearEmbedding(ple_edges, d_emb=d_num_emb)
            non_num_cont = [i for i in self.cont_indices if i not in num_indices]
            cont_dim = len(num_indices) * d_num_emb + len(non_num_cont)
            self.non_num_cont_indices = non_num_cont
        elif num_emb_type == "periodic":
            self.num_emb = PeriodicEmbedding(len(num_indices), n_freqs=n_freqs, sigma=sigma, d_emb=d_num_emb)
            non_num_cont = [i for i in self.cont_indices if i not in num_indices]
            cont_dim = len(num_indices) * d_num_emb + len(non_num_cont)
            self.non_num_cont_indices = non_num_cont
        else:
            raise ValueError(f"Unknown num_emb_type: {num_emb_type}")

        in_dim = cont_dim + cat_dim
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, int(h)))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(int(h)))
            layers.append(_get_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(float(dropout)))
            prev = int(h)
        layers.append(nn.Linear(prev, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.num_emb is None:
            parts.append(x[:, self.cont_indices])
        else:
            parts.append(self.num_emb(x[:, self.num_indices]))
            if self.non_num_cont_indices:
                parts.append(x[:, self.non_num_cont_indices])

        if self.cat_embs is not None:
            for idx_pos, col_idx in enumerate(self.cat_indices):
                cat_ids = x[:, col_idx].long().clamp(min=0, max=self.cat_embs[idx_pos].num_embeddings - 1)
                parts.append(self.cat_embs[idx_pos](cat_ids))

        feat = torch.cat(parts, dim=1)
        return self.head(feat).squeeze(-1)


class _ResNetBlock(nn.Module):
    """Tabular ResNet block (Gorishniy et al., 2021)."""

    def __init__(self, d_block: int, activation: str, dropout: float, use_batch_norm: bool):
        super().__init__()
        layers: list[nn.Module] = []
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(d_block))
        layers.append(_get_activation(activation))
        if dropout > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        layers.append(nn.Linear(d_block, d_block))
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(d_block))
        layers.append(_get_activation(activation))
        if dropout > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        layers.append(nn.Linear(d_block, d_block))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResNetNet(nn.Module):
    """Tabular ResNet architecture for binary classification."""

    def __init__(
        self,
        in_dim: int,
        d_block: int = 64,
        n_blocks: int = 2,
        activation: str = "silu",
        dropout: float = 0.2,
        use_batch_norm: bool = True,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_block)
        self.blocks = nn.ModuleList(
            [_ResNetBlock(d_block, activation, dropout, use_batch_norm) for _ in range(n_blocks)]
        )
        head_layers: list[nn.Module] = []
        if use_batch_norm:
            head_layers.append(nn.BatchNorm1d(d_block))
        head_layers.append(_get_activation(activation))
        head_layers.append(nn.Linear(d_block, 1))
        self.head = nn.Sequential(*head_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


class _BatchEnsembleLinear(nn.Module):
    """Rank-1 BatchEnsemble linear layer for TabM (Gorishniy et al., 2024)."""

    def __init__(self, in_features: int, out_features: int, k: int):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.r = nn.Parameter(torch.ones(k, in_features) + 0.1 * torch.randn(k, in_features))
        self.s = nn.Parameter(torch.ones(k, out_features) + 0.1 * torch.randn(k, out_features))
        self.bias = nn.Parameter(torch.zeros(k, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, k, in_features)
        x_scaled = x * self.r.unsqueeze(0)
        out = torch.einsum("bki,oi->bko", x_scaled, self.weight)
        out = out * self.s.unsqueeze(0) + self.bias.unsqueeze(0)
        return out


class TabMNet(nn.Module):
    """TabM multi-head BatchEnsemble MLP returning logits of shape (B, k)."""

    def __init__(
        self,
        in_dim: int,
        k: int = 8,
        hidden_dims: tuple[int, ...] = (64, 32),
        activation: str = "silu",
        dropout: float = 0.2,
        use_batch_norm: bool = True,
    ):
        super().__init__()
        self.k = k
        self.layers = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.acts = nn.ModuleList()
        self.drops = nn.ModuleList()
        prev = in_dim
        for h in hidden_dims:
            self.layers.append(_BatchEnsembleLinear(prev, int(h), k))
            self.bns.append(nn.BatchNorm1d(int(h)) if use_batch_norm else nn.Identity())
            self.acts.append(_get_activation(activation))
            self.drops.append(nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity())
            prev = int(h)
        self.head = _BatchEnsembleLinear(prev, 1, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in_dim) -> expand to (B, k, in_dim)
        B = x.shape[0]
        h = x.unsqueeze(1).expand(B, self.k, -1)
        for lin, bn, act, drop in zip(self.layers, self.bns, self.acts, self.drops):
            h = lin(h)
            if not isinstance(bn, nn.Identity):
                # Apply BatchNorm1d across (B*k, D)
                D = h.shape[-1]
                h = bn(h.reshape(B * self.k, D)).reshape(B, self.k, D)
            h = drop(act(h))
        return self.head(h).squeeze(-1)  # (B, k)


class TabularANNv2Classifier(BaseEstimator, ClassifierMixin):
    """Sklearn-compatible PyTorch Tabular ANN v2 for single-change ablation studies."""

    def __init__(
        self,
        num_indices: tuple[int, ...] = (0, 3, 4, 7, 9),
        num_emb_type: str = "none",
        ple_bins: int = 16,
        periodic_freqs: int = 8,
        periodic_sigma: float = 0.1,
        d_num_emb: int = 8,
        cat_indices: tuple[int, ...] = (),
        d_cat_emb: int = 4,
        arch_type: str = "mlp",
        resnet_d_block: int = 64,
        resnet_n_blocks: int = 2,
        tabm_k: int = 8,
        hidden_dims: tuple[int, ...] = (64, 32),
        activation: str = "silu",
        dropout: float = 0.2,
        weight_decay: float = 1e-4,
        use_batch_norm: bool = True,
        optimizer: str = "adamw",
        lr: float = 1e-3,
        lr_schedule: str = "cosine",
        batch_size: int = 32,
        max_epochs: int = 120,
        early_stopping: bool = True,
        val_frac: float = 0.15,
        patience: int = 15,
        min_delta: float = 1e-4,
        label_smoothing: float = 0.0,
        use_swa: bool = False,
        swa_start: int = 15,
        random_state: int = SEED,
    ):
        self.num_indices = num_indices
        self.num_emb_type = num_emb_type
        self.ple_bins = ple_bins
        self.periodic_freqs = periodic_freqs
        self.periodic_sigma = periodic_sigma
        self.d_num_emb = d_num_emb
        self.cat_indices = cat_indices
        self.d_cat_emb = d_cat_emb
        self.arch_type = arch_type
        self.resnet_d_block = resnet_d_block
        self.resnet_n_blocks = resnet_n_blocks
        self.tabm_k = tabm_k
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
        self.label_smoothing = label_smoothing
        self.use_swa = use_swa
        self.swa_start = swa_start
        self.random_state = random_state

    def fit(self, X, y):
        torch.set_num_threads(1)
        set_all_seeds(int(self.random_state))

        X_arr = np.asarray(X, dtype=np.float32)
        y_raw = np.asarray(y)
        self.classes_ = np.unique(y_raw)
        y_bin = (y_raw == self.classes_[1]).astype(np.float32)
        self.n_features_in_ = X_arr.shape[1]

        num_idx = [int(i) for i in self.num_indices]
        other_idx = [i for i in range(self.n_features_in_) if i not in num_idx]

        if self.early_stopping and self.val_frac > 0.0 and len(y_bin) >= 20:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=self.val_frac, random_state=int(self.random_state))
            tr_idx, val_idx = next(sss.split(X_arr, y_bin))
            X_tr, y_tr = X_arr[tr_idx], y_bin[tr_idx]
            X_val, y_val = X_arr[val_idx], y_bin[val_idx]
        else:
            X_tr, y_tr = X_arr, y_bin
            X_val, y_val = None, None

        ple_edges = None
        if self.num_emb_type == "ple":
            ple_edges = _compute_ple_bins(X_tr[:, num_idx], n_bins=int(self.ple_bins))

        cat_idx = [int(i) for i in self.cat_indices]
        self.cat_vocabs_: dict[int, dict[int, int]] = {}
        cat_vocab_sizes: list[int] = []
        if cat_idx:
            X_tr = X_tr.copy()
            if X_val is not None:
                X_val = X_val.copy()
            for c in cat_idx:
                uniq = sorted({int(round(v)) for v in X_tr[:, c]})
                vocab = {val: idx + 1 for idx, val in enumerate(uniq)}  # 0 reserved for <UNK>
                self.cat_vocabs_[c] = vocab
                cat_vocab_sizes.append(len(vocab) + 1)
                X_tr[:, c] = [vocab.get(int(round(v)), 0) for v in X_tr[:, c]]
                if X_val is not None:
                    X_val[:, c] = [vocab.get(int(round(v)), 0) for v in X_val[:, c]]

        if self.arch_type == "mlp":
            net = TabularANNv2Net(
                n_total_features=self.n_features_in_,
                num_indices=num_idx,
                other_indices=other_idx,
                num_emb_type=self.num_emb_type,
                ple_edges=ple_edges,
                n_freqs=int(self.periodic_freqs),
                sigma=float(self.periodic_sigma),
                d_num_emb=int(self.d_num_emb),
                cat_indices=cat_idx,
                cat_vocab_sizes=cat_vocab_sizes,
                d_cat_emb=int(self.d_cat_emb),
                hidden_dims=tuple(int(h) for h in self.hidden_dims),
                activation=self.activation,
                dropout=float(self.dropout),
                use_batch_norm=bool(self.use_batch_norm),
            )
        elif self.arch_type == "resnet":
            net = TabularResNetNet(
                in_dim=self.n_features_in_,
                d_block=int(self.resnet_d_block),
                n_blocks=int(self.resnet_n_blocks),
                activation=self.activation,
                dropout=float(self.dropout),
                use_batch_norm=bool(self.use_batch_norm),
            )
        elif self.arch_type == "tabm":
            net = TabMNet(
                in_dim=self.n_features_in_,
                k=int(self.tabm_k),
                hidden_dims=tuple(int(h) for h in self.hidden_dims),
                activation=self.activation,
                dropout=float(self.dropout),
                use_batch_norm=bool(self.use_batch_norm),
            )
        else:
            raise ValueError(f"Unknown arch_type: {self.arch_type}")

        self.n_params_ = int(sum(p.numel() for p in net.parameters() if p.requires_grad))

        if self.optimizer == "adamw":
            opt = torch.optim.AdamW(net.parameters(), lr=float(self.lr), weight_decay=float(self.weight_decay))
        else:
            opt = torch.optim.Adam(net.parameters(), lr=float(self.lr), weight_decay=float(self.weight_decay))

        if self.lr_schedule == "cosine":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(self.max_epochs)))
        elif self.lr_schedule == "plateau":
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
        else:
            sched = None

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

        swa_model = torch.optim.swa_utils.AveragedModel(net) if self.use_swa else None
        best_is_swa = False
        best_swa_state = None
        if self.use_swa and self.use_batch_norm:
            bn_loader = DataLoader(ds, batch_size=max(2, bs), shuffle=False, drop_last=drop_last)
        else:
            bn_loader = None

        if X_val is not None:
            X_val_t = torch.from_numpy(X_val)
            y_val_t = torch.from_numpy(y_val)

        eps = float(self.label_smoothing)
        for epoch in range(1, int(self.max_epochs) + 1):
            net.train()
            train_loss_sum = 0.0
            n_seen = 0
            for xb, yb in loader:
                if self.use_batch_norm and xb.shape[0] < 2:
                    continue
                opt.zero_grad()
                yb_target = yb * (1.0 - eps) + 0.5 * eps if eps > 0.0 else yb
                out = net(xb)
                if self.arch_type == "tabm":
                    loss = criterion(out, yb_target.unsqueeze(1).expand_as(out))
                else:
                    loss = criterion(out, yb_target)
                loss.backward()
                opt.step()
                train_loss_sum += float(loss.item()) * xb.shape[0]
                n_seen += xb.shape[0]

            use_swa_now = bool(swa_model is not None and epoch >= int(self.swa_start))
            if use_swa_now:
                swa_model.update_parameters(net)
                if bn_loader is not None:
                    torch.optim.swa_utils.update_bn(bn_loader, swa_model)

            eval_model = swa_model if use_swa_now else net
            if X_val is not None:
                eval_model.eval()
                with torch.no_grad():
                    val_out = eval_model(X_val_t)
                    if self.arch_type == "tabm":
                        val_prob_mean = torch.sigmoid(val_out).mean(dim=1).clamp(1e-7, 1.0 - 1e-7)
                        val_loss = float(nn.functional.binary_cross_entropy(val_prob_mean, y_val_t).item())
                    else:
                        val_loss = float(criterion(val_out, y_val_t).item())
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
                if use_swa_now:
                    best_is_swa = True
                    best_swa_state = copy.deepcopy(swa_model.state_dict())
                else:
                    best_is_swa = False
                    best_state = copy.deepcopy(net.state_dict())
                wait = 0
            else:
                wait += 1
                if self.early_stopping and wait >= int(self.patience):
                    break

        if best_is_swa and swa_model is not None and best_swa_state is not None:
            swa_model.load_state_dict(best_swa_state)
            swa_model.eval()
            self.model_ = swa_model
        else:
            net.load_state_dict(best_state)
            net.eval()
            self.model_ = net
        return self

    def predict_proba(self, X) -> np.ndarray:
        self.model_.eval()
        X_arr = np.asarray(X, dtype=np.float32).copy()
        if self.cat_vocabs_:
            for c, vocab in self.cat_vocabs_.items():
                X_arr[:, c] = [vocab.get(int(round(v)), 0) for v in X_arr[:, c]]
        with torch.no_grad():
            logits = self.model_(torch.from_numpy(X_arr)).cpu().numpy()
        p = expit(logits.astype(np.float64))
        if p.ndim == 2:
            p = p.mean(axis=1)
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
