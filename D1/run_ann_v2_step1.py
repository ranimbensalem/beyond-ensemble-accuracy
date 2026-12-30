"""Step 1: Inner-CV error analysis and train/validation learning curves on D1.

Strictly uses ONLY outer fold 0's training set (734 rows) via 5-fold inner
StratifiedKFold. Outer test folds are NEVER touched.
No model code in src/ is modified. Outputs written to results/D1_ann_v2/.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from D1.load_dataset import load_dataset
from src.ann import CholesterolZeroTransformer, _MLPNet, set_all_seeds
from src.tuning import ARCH_MAP, SEED, get_outer_splits


def _load_fold0_tpe_params() -> dict:
    fpath = (
        ROOT
        / "results"
        / "D1_ann_v2"
        / "cache_step0"
        / "PyTorch_ANN__Optuna_TPE__tpe_t15_in3_cz1_ind1_fold00.json"
    )
    with open(fpath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return json.loads(data["param_log"]["best_params_json"])


def _train_ann_with_curves(
    X_tr_arr: np.ndarray,
    y_tr_arr: np.ndarray,
    X_val_arr: np.ndarray,
    y_val_arr: np.ndarray,
    params: dict,
    max_epochs: int = 120,
    seed: int = SEED,
) -> tuple[list[dict], np.ndarray, int]:
    torch.set_num_threads(1)
    set_all_seeds(seed)

    dims = ARCH_MAP[params["arch"]]
    net = _MLPNet(
        in_features=X_tr_arr.shape[1],
        hidden_dims=dims,
        activation=params["activation"],
        dropout=float(params["dropout"]),
        use_batch_norm=bool(params["use_batch_norm"]),
    )
    if params["optimizer"] == "adamw":
        opt = torch.optim.AdamW(
            net.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"])
        )
    else:
        opt = torch.optim.Adam(
            net.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"])
        )

    if params["lr_schedule"] == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    elif params["lr_schedule"] == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    else:
        sched = None

    criterion = nn.BCEWithLogitsLoss()
    gen = torch.Generator()
    gen.manual_seed(seed)
    ds = TensorDataset(
        torch.from_numpy(X_tr_arr.astype(np.float32)),
        torch.from_numpy(y_tr_arr.astype(np.float32)),
    )
    bs = min(int(params["batch_size"]), len(X_tr_arr))
    drop_last = bool(params["use_batch_norm"] and len(X_tr_arr) > bs and (len(X_tr_arr) % bs == 1))
    loader = DataLoader(ds, batch_size=max(2, bs), shuffle=True, generator=gen, drop_last=drop_last)

    X_tr_t = torch.from_numpy(X_tr_arr.astype(np.float32))
    X_val_t = torch.from_numpy(X_val_arr.astype(np.float32))
    y_val_t = torch.from_numpy(y_val_arr.astype(np.float32))

    best_loss = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(net.state_dict())
    curve_rows = []

    for epoch in range(1, max_epochs + 1):
        net.train()
        for xb, yb in loader:
            if params["use_batch_norm"] and xb.shape[0] < 2:
                continue
            opt.zero_grad()
            loss = criterion(net(xb), yb)
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            tr_logits = net(X_tr_t)
            tr_loss = float(criterion(tr_logits, torch.from_numpy(y_tr_arr.astype(np.float32))).item())
            tr_prob = expit(tr_logits.numpy())
            tr_acc = float(accuracy_score(y_tr_arr, (tr_prob >= 0.5).astype(int)))

            val_logits = net(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_prob = expit(val_logits.numpy())
            val_acc = float(accuracy_score(y_val_arr, (val_prob >= 0.5).astype(int)))
            val_auc = float(roc_auc_score(y_val_arr, val_prob))

        if sched is not None:
            if params["lr_schedule"] == "plateau":
                sched.step(val_loss)
            else:
                sched.step()

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(net.state_dict())

        curve_rows.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "val_loss": val_loss,
                "train_acc": tr_acc,
                "val_acc": val_acc,
                "val_roc_auc": val_auc,
            }
        )

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        best_val_prob = expit(net(X_val_t).numpy())
    return curve_rows, best_val_prob, best_epoch


def main() -> None:
    out_dir = ROOT / "results" / "D1_ann_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset("D1", drop_duplicates=True)
    splits = get_outer_splits(X, y)
    outer_tr_idx, _ = splits[0]
    X_outer_tr = X.iloc[outer_tr_idx].reset_index(drop=True)
    y_outer_tr = y.iloc[outer_tr_idx].reset_index(drop=True)

    params = _load_fold0_tpe_params()
    print(f"[Step 1] Using Fold-0 TPE params (tuned strictly on outer train): {params}")

    inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_ann_prob = np.zeros(len(X_outer_tr), dtype=float)
    oof_cb_prob = np.zeros(len(X_outer_tr), dtype=float)
    all_curves = []
    best_epochs = []

    for in_k, (in_tr, in_val) in enumerate(inner_skf.split(X_outer_tr, y_outer_tr)):
        X_tr_df, y_tr = X_outer_tr.iloc[in_tr], y_outer_tr.iloc[in_tr].to_numpy()
        X_val_df, y_val = X_outer_tr.iloc[in_val], y_outer_tr.iloc[in_val].to_numpy()

        # Fit preprocessing strictly on inner train fold
        cz = CholesterolZeroTransformer(add_indicator=True)
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()

        X_tr_proc = sc.fit_transform(imp.fit_transform(cz.fit_transform(X_tr_df)))
        X_val_proc = sc.transform(imp.transform(cz.transform(X_val_df)))

        curves, val_prob_ann, best_ep = _train_ann_with_curves(
            X_tr_proc, y_tr, X_val_proc, y_val, params, max_epochs=120, seed=SEED
        )
        for c in curves:
            c["inner_fold"] = in_k
        all_curves.extend(curves)
        best_epochs.append(best_ep)
        oof_ann_prob[in_val] = val_prob_ann

        # CatBoost (untuned) on exact same inner split (without chol=0, matching Stage 0)
        imp_cb = SimpleImputer(strategy="median")
        sc_cb = StandardScaler()
        X_tr_cb = sc_cb.fit_transform(imp_cb.fit_transform(X_tr_df))
        X_val_cb = sc_cb.transform(imp_cb.transform(X_val_df))
        cb = CatBoostClassifier(
            iterations=300, verbose=0, random_seed=SEED, thread_count=1, allow_writing_files=False
        )
        cb.fit(X_tr_cb, y_tr)
        oof_cb_prob[in_val] = cb.predict_proba(X_val_cb)[:, 1]

    # 1. Learning curves summary
    curves_df = pd.DataFrame(all_curves)
    curves_mean = curves_df.groupby("epoch", as_index=False).mean(numeric_only=True)
    curves_mean.to_csv(out_dir / "step1_inner_learning_curves.csv", index=False)

    min_val_loss_row = curves_mean.loc[curves_mean["val_loss"].idxmin()]
    max_val_auc_row = curves_mean.loc[curves_mean["val_roc_auc"].idxmax()]
    print(
        f"[Step 1] Mean best_epoch={np.mean(best_epochs):.1f} | "
        f"Curve min val_loss={min_val_loss_row['val_loss']:.4f} at epoch {int(min_val_loss_row['epoch'])} | "
        f"max val_auc={max_val_auc_row['val_roc_auc']:.4f} at epoch {int(max_val_auc_row['epoch'])}"
    )

    # Plot learning curves
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].plot(curves_mean["epoch"], curves_mean["train_loss"], label="Train Loss")
    axes[0].plot(curves_mean["epoch"], curves_mean["val_loss"], label="Val Loss")
    axes[0].axvline(min_val_loss_row["epoch"], color="gray", linestyle="--", alpha=0.7, label=f"Min Val Loss (ep {int(min_val_loss_row['epoch'])})")
    axes[0].set_title("Inner-CV Loss Curves (5-fold on Outer Train 0)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(curves_mean["epoch"], curves_mean["train_acc"] * 100, label="Train Acc")
    axes[1].plot(curves_mean["epoch"], curves_mean["val_acc"] * 100, label="Val Acc")
    axes[1].plot(curves_mean["epoch"], curves_mean["val_roc_auc"] * 100, label="Val ROC-AUC")
    axes[1].set_title("Inner-CV Accuracy & ROC-AUC Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "step1_learning_curves.png", dpi=150)
    plt.close()

    # 2. Inner OOF summary
    y_true = y_outer_tr.to_numpy()
    ann_pred = (oof_ann_prob >= 0.5).astype(int)
    cb_pred = (oof_cb_prob >= 0.5).astype(int)

    summary_rows = []
    for name, prob, pred in [
        ("PyTorch ANN (Fold0 TPE, inner OOF)", oof_ann_prob, ann_pred),
        ("CatBoost (untuned, inner OOF)", oof_cb_prob, cb_pred),
    ]:
        summary_rows.append(
            {
                "model": name,
                "n_samples": len(y_true),
                "accuracy": float(accuracy_score(y_true, pred)),
                "f1": float(f1_score(y_true, pred)),
                "roc_auc": float(roc_auc_score(y_true, prob)),
                "log_loss": float(log_loss(y_true, prob)),
                "brier_score": float(brier_score_loss(y_true, prob)),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "step1_inner_oof_summary.csv", index=False)

    # 3. Error breakdown
    ann_ok = ann_pred == y_true
    cb_ok = cb_pred == y_true
    groups = np.where(
        ann_ok & cb_ok,
        "Both_right",
        np.where(
            (~ann_ok) & (~cb_ok),
            "Both_wrong",
            np.where((~ann_ok) & cb_ok, "ANN_wrong_CB_right", "CB_wrong_ANN_right"),
        ),
    )

    df_err = X_outer_tr.copy()
    df_err["y_true"] = y_true
    df_err["ann_prob"] = oof_ann_prob
    df_err["cb_prob"] = oof_cb_prob
    df_err["group"] = groups
    df_err["chol_is_zero"] = (df_err["cholesterol"] == 0).astype(float)
    df_err["ann_borderline"] = ((df_err["ann_prob"] >= 0.35) & (df_err["ann_prob"] <= 0.65)).astype(float)

    breakdown = (
        df_err.groupby("group")
        .agg(
            count=("y_true", "count"),
            pct=("y_true", lambda s: len(s) / len(df_err) * 100.0),
            target_pos_rate=("y_true", "mean"),
            ann_borderline_rate=("ann_borderline", "mean"),
            chol_is_zero_rate=("chol_is_zero", "mean"),
            age_mean=("age", "mean"),
            max_hr_mean=("max heart rate", "mean"),
            oldpeak_mean=("oldpeak", "mean"),
            st_slope_mean=("ST slope", "mean"),
            chest_pain_mean=("chest pain type", "mean"),
            ex_angina_mean=("exercise angina", "mean"),
        )
        .reset_index()
    )
    breakdown.to_csv(out_dir / "step1_inner_error_breakdown.csv", index=False)

    print("\n=== Inner OOF Summary ===")
    print(summary_df.to_string(index=False))
    print("\n=== Inner OOF Error Breakdown ===")
    print(breakdown.to_string(index=False))


if __name__ == "__main__":
    main()
