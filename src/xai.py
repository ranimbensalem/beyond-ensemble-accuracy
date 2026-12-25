"""Explainable AI (SHAP, Permutation Importance, LIME, Agreement, Error & Reliability Analysis) (Rules R1, R2)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import kendalltau, spearmanr
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from src.ann import PyTorchTabularClassifier, SeedEnsembleANN, make_enhanced_pipeline, set_all_seeds
from src.tuning import SEED


def get_transformed_feature_names(pipe, raw_columns: list[str]) -> list[str]:
    """Return exact feature names output by pipeline preprocessors."""
    pre = pipe[:-1]
    try:
        names = list(pre.get_feature_names_out(raw_columns))
        # Strip sklearn step prefixes if present (e.g. 'chol_zero__age' -> 'age')
        cleaned = [n.split("__")[-1] for n in names]
        return cleaned
    except Exception:
        if "chol_zero" in pipe.named_steps and pipe.named_steps["chol_zero"].add_indicator:
            return list(raw_columns) + ["cholesterol_missing"]
        return list(raw_columns)


def compute_shap_values_fold(
    model_kind: str,
    model_obj: Any,
    X_tr_trans: np.ndarray,
    X_te_trans: np.ndarray,
    seed: int = SEED,
    bg_size: int = 40,
    kernel_nsamples: int = 200,
) -> dict[str, Any]:
    """Compute held-out SHAP values + additivity error for ANN, CatBoost, or Random Forest."""
    np.random.seed(seed)
    X_tr_f = np.asarray(X_tr_trans, dtype=np.float64)
    X_te_f = np.asarray(X_te_trans, dtype=np.float64)

    if model_kind == "catboost":
        explainer = shap.TreeExplainer(model_obj)
        sv = np.asarray(explainer.shap_values(X_te_f), dtype=np.float64)
        ev = explainer.expected_value
        base_val = float(ev[1] if isinstance(ev, (list, np.ndarray)) and np.ndim(ev) > 0 and len(ev) > 1 else np.ravel(ev)[0])
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        preds = np.asarray(model_obj.predict(X_te_f, prediction_type="RawFormulaVal"), dtype=np.float64)
        space = "log_odds"
    elif model_kind == "rf":
        explainer = shap.TreeExplainer(model_obj)
        sv_raw = explainer.shap_values(X_te_f)
        if isinstance(sv_raw, list):
            sv = np.asarray(sv_raw[1], dtype=np.float64)
        else:
            sv_arr = np.asarray(sv_raw, dtype=np.float64)
            sv = sv_arr[:, :, 1] if sv_arr.ndim == 3 else sv_arr
        ev = explainer.expected_value
        base_val = float(ev[1] if isinstance(ev, (list, np.ndarray)) and np.ndim(ev) > 0 and len(ev) > 1 else np.ravel(ev)[0])
        preds = np.asarray(model_obj.predict_proba(X_te_f)[:, 1], dtype=np.float64)
        space = "probability"
    elif model_kind == "ann":
        k_bg = min(bg_size, len(X_tr_f))
        bg = shap.kmeans(X_tr_f, k_bg)
        explainer = shap.KernelExplainer(
            lambda x: model_obj.predict_proba(np.asarray(x, dtype=np.float32))[:, 1],
            bg,
        )
        sv = np.asarray(explainer.shap_values(X_te_f, nsamples=kernel_nsamples, silent=True), dtype=np.float64)
        if sv.ndim == 3:
            sv = sv[:, :, 0]
        base_val = float(np.ravel(explainer.expected_value)[0])
        preds = np.asarray(model_obj.predict_proba(X_te_f)[:, 1], dtype=np.float64)
        space = "probability"
    else:
        raise ValueError(f"Unsupported model_kind: {model_kind}")

    reconstructed = base_val + sv.sum(axis=1)
    additivity_max_err = float(np.max(np.abs(reconstructed - preds)))
    additivity_mean_err = float(np.mean(np.abs(reconstructed - preds)))

    return {
        "shap_values": sv,
        "base_value": base_val,
        "predictions": preds,
        "output_space": space,
        "additivity_max_err": additivity_max_err,
        "additivity_mean_err": additivity_mean_err,
        "bg_samples": int(bg_size if model_kind == "ann" else len(X_tr_f)),
    }


def _roc_auc_scorer(est, X, y_true) -> float:
    return float(roc_auc_score(y_true, est.predict_proba(X)[:, 1]))


def compute_perm_importance_fold(
    model_obj: Any,
    X_te_trans: np.ndarray,
    y_te: np.ndarray,
    n_repeats: int = 15,
    seed: int = SEED,
) -> np.ndarray:
    """Compute ROC-AUC permutation importance on held-out transformed features."""
    res = permutation_importance(
        model_obj,
        X_te_trans,
        y_te,
        scoring=_roc_auc_scorer,
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    return np.asarray(res.importances_mean, dtype=np.float64)


def run_noise_feature_sanity(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_te: pd.DataFrame,
    y_te: pd.Series,
    ann_params: dict[str, Any],
    cb_params: dict[str, Any],
    rf_params: dict[str, Any],
    seed: int = SEED,
) -> pd.DataFrame:
    """V8 sanity check: add a pure random noise feature and verify its permutation importance ~ 0."""
    from src.tuning import build_estimator_from_params

    rng = np.random.default_rng(seed)
    X_tr_n = X_tr.copy()
    X_te_n = X_te.copy()
    X_tr_n["random_noise"] = rng.normal(0.0, 1.0, size=len(X_tr_n))
    X_te_n["random_noise"] = rng.normal(0.0, 1.0, size=len(X_te_n))

    rows = []
    for name, key, params in [
        ("Enhanced ANN", "PyTorch ANN", ann_params),
        ("CatBoost", "CatBoost", cb_params),
        ("Random Forest", "Random Forest", rf_params),
    ]:
        set_all_seeds(seed)
        est = build_estimator_from_params(key, params, seed=seed)
        pipe = make_enhanced_pipeline(est, treat_chol_zero=True, add_missing_indicator=True, scale=True)
        pipe.fit(X_tr_n, y_tr)
        X_te_t = pipe[:-1].transform(X_te_n)
        fnames = get_transformed_feature_names(pipe, list(X_tr_n.columns))
        perm = compute_perm_importance_fold(pipe.named_steps["model"], X_te_t, y_te.to_numpy(), n_repeats=20, seed=seed)
        noise_idx = fnames.index("random_noise")
        max_real = float(np.max([v for i, v in enumerate(perm) if i != noise_idx]))
        rows.append({
            "model": name,
            "noise_perm_importance": float(perm[noise_idx]),
            "max_real_feature_importance": max_real,
            "abs_noise_lt_0_02": bool(abs(perm[noise_idx]) < 0.02),
        })
    return pd.DataFrame(rows)


def compute_rank_agreement(
    scores_dict: dict[str, np.ndarray],
    feature_names: list[str],
) -> pd.DataFrame:
    """Compute Spearman, Kendall, Top-3, and Top-5 overlap across explanation vectors."""
    keys = list(scores_dict.keys())
    rows = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a_name, b_name = keys[i], keys[j]
            va = np.asarray(scores_dict[a_name], dtype=float)
            vb = np.asarray(scores_dict[b_name], dtype=float)
            rho, p_rho = spearmanr(va, vb)
            tau, p_tau = kendalltau(va, vb)
            top3_a = set(np.argsort(-va)[:3])
            top3_b = set(np.argsort(-vb)[:3])
            top5_a = set(np.argsort(-va)[:5])
            top5_b = set(np.argsort(-vb)[:5])
            rows.append({
                "pair": f"{a_name} vs {b_name}",
                "spearman_rho": float(rho),
                "spearman_p": float(p_rho),
                "kendall_tau": float(tau),
                "kendall_p": float(p_tau),
                "top3_overlap": len(top3_a & top3_b) / 3.0,
                "top5_overlap": len(top5_a & top5_b) / 5.0,
                "top3_a": ", ".join(feature_names[k] for k in np.argsort(-va)[:3]),
                "top3_b": ", ".join(feature_names[k] for k in np.argsort(-vb)[:3]),
            })
    return pd.DataFrame(rows)


def plot_global_importance(
    mean_shap: dict[str, np.ndarray],
    std_shap: dict[str, np.ndarray],
    mean_perm: dict[str, np.ndarray],
    feature_names: list[str],
    out_dir: Path,
) -> None:
    """Bar chart comparing mean(|SHAP|) and permutation importance across the 3 models."""
    models = list(mean_shap.keys())
    # Sort features by average normalized SHAP across the 3 models
    norm_shaps = [mean_shap[m] / (mean_shap[m].sum() + 1e-12) for m in models]
    order = np.argsort(np.mean(norm_shaps, axis=0))
    f_sorted = [feature_names[i] for i in order]
    y_pos = np.arange(len(f_sorted))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5), sharey=True)
    colors = {"Enhanced ANN": "#9467bd", "CatBoost": "#d62728", "Random Forest": "#1f77b4"}
    width = 0.25
    for idx, m in enumerate(models):
        vals = (mean_shap[m] / (mean_shap[m].sum() + 1e-12))[order] * 100
        axes[0].barh(y_pos + (idx - 1) * width, vals, height=width, label=m, color=colors.get(m, None))
        pvals = mean_perm[m][order]
        axes[1].barh(y_pos + (idx - 1) * width, pvals, height=width, label=m, color=colors.get(m, None))

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(f_sorted)
    axes[0].set_xlabel("Normalized Mean |SHAP| Share (%)")
    axes[0].set_title("Global SHAP Importance (Held-Out Folds)")
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Permutation Importance (ROC-AUC drop)")
    axes[1].set_title("Global Permutation Importance (Held-Out Folds)")
    axes[1].axvline(0.0, color="k", lw=0.8, ls="--")

    plt.tight_layout()
    plt.savefig(out_dir / "xai_global_bar.png", dpi=150)
    plt.close()


def plot_beeswarm_panel(
    shap_by_model: dict[str, np.ndarray],
    X_disp_by_model: dict[str, np.ndarray],
    feature_names: list[str],
    out_dir: Path,
) -> None:
    """Create SHAP beeswarm summary plots for Enhanced ANN, CatBoost, and Random Forest."""
    for m_name, sv in shap_by_model.items():
        safe = m_name.lower().replace(" ", "_")
        plt.figure(figsize=(8.2, 5.2))
        shap.summary_plot(
            sv,
            X_disp_by_model[m_name],
            feature_names=feature_names,
            show=False,
            max_display=len(feature_names),
        )
        plt.title(f"SHAP Beeswarm — {m_name} (Held-Out Samples)")
        plt.tight_layout()
        plt.savefig(out_dir / f"xai_beeswarm_{safe}.png", dpi=150, bbox_inches="tight")
        plt.close()


def plot_local_patient_comparison(
    patient_tag: str,
    sample_idx: int,
    y_true: int,
    ann_prob: float,
    cb_prob: float,
    feature_names: list[str],
    raw_row: pd.Series,
    ann_sv: np.ndarray,
    ann_base: float,
    cb_sv: np.ndarray,
    cb_base: float,
    lime_ann: list[tuple[str, float]],
    lime_cb: list[tuple[str, float]],
    out_path: Path,
) -> None:
    """Side-by-side SHAP waterfall (top) and LIME bars (bottom) for ANN vs CatBoost."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5))

    def _draw_waterfall(ax, sv, base, title, top_k=8):
        order = np.argsort(np.abs(sv))[::-1][:top_k][::-1]
        vals = sv[order]
        labels = [f"{feature_names[i]} = {raw_row.get(feature_names[i], 0):.2g}" if feature_names[i] in raw_row else feature_names[i] for i in order]
        cols = ["#d62728" if v > 0 else "#1f77b4" for v in vals]
        ax.barh(np.arange(len(vals)), vals, color=cols)
        ax.set_yticks(np.arange(len(vals)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.axvline(0.0, color="k", lw=0.8)
        ax.set_title(f"{title}\n(base={base:.3f}, sum={base+sv.sum():.3f})", fontsize=9.5)
        ax.set_xlabel("SHAP contribution")

    def _draw_lime(ax, lime_list, title):
        items = lime_list[:8][::-1]
        labels = [lbl for lbl, _ in items]
        vals = [val for _, val in items]
        cols = ["#d62728" if v > 0 else "#1f77b4" for v in vals]
        ax.barh(np.arange(len(vals)), vals, color=cols)
        ax.set_yticks(np.arange(len(vals)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.axvline(0.0, color="k", lw=0.8)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("LIME local weight (disease=1)")

    _draw_waterfall(axes[0, 0], ann_sv, ann_base, f"Enhanced ANN SHAP — {patient_tag} (p={ann_prob:.3f})")
    _draw_waterfall(axes[0, 1], cb_sv, cb_base, f"CatBoost SHAP (log-odds) — {patient_tag} (p={cb_prob:.3f})")
    _draw_lime(axes[1, 0], lime_ann, f"Enhanced ANN LIME — {patient_tag}")
    _draw_lime(axes[1, 1], lime_cb, f"CatBoost LIME — {patient_tag}")

    fig.suptitle(
        f"Local Explanation: {patient_tag} | Patient #{sample_idx} | True Target={y_true} | "
        f"ANN p={ann_prob:.3f}, CatBoost p={cb_prob:.3f}",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def explain_lime_instance(
    X_tr_trans: np.ndarray,
    x_te_row: np.ndarray,
    feature_names: list[str],
    predict_fn,
    seed: int = SEED,
) -> list[tuple[str, float]]:
    """Run LIME Tabular explanation fitted strictly on training fold data."""
    explainer = LimeTabularExplainer(
        training_data=np.asarray(X_tr_trans, dtype=float),
        feature_names=feature_names,
        class_names=["healthy", "disease"],
        mode="classification",
        random_state=seed,
        discretize_continuous=True,
    )
    exp = explainer.explain_instance(
        np.asarray(x_te_row, dtype=float),
        predict_fn,
        num_features=min(10, len(feature_names)),
        num_samples=1000,
    )
    return exp.as_list()
