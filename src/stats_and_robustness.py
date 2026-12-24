"""Statistical tests (Nadeau-Bengio, Wilcoxon, Holm-Bonferroni) and training-only robustness checks (Rules R1, R2)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.ann import make_enhanced_pipeline, set_all_seeds
from src.tuning import (
    SEED,
    build_estimator_from_params,
    compute_metrics_row,
    get_outer_splits,
)


def nadeau_bengio_ttest(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_train: float,
    n_test: float,
) -> dict[str, float]:
    """Nadeau & Bengio (2003) corrected resampled paired t-test on K CV folds."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if len(a) != len(b):
        raise ValueError("Paired score arrays must have equal length.")
    k = len(a)
    diff = a - b
    mean_diff = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    if sd == 0.0:
        return {
            "mean_diff": mean_diff,
            "std_diff": 0.0,
            "t_stat": 0.0,
            "p_value": 1.0,
            "cohens_dz": 0.0,
        }
    corr_factor = (1.0 / k) + (float(n_test) / float(n_train))
    se = np.sqrt(corr_factor * (sd ** 2))
    t_stat = float(mean_diff / se)
    p_val = float(2.0 * stats.t.sf(np.abs(t_stat), df=k - 1))
    cohens_dz = float(mean_diff / sd)
    return {
        "mean_diff": mean_diff,
        "std_diff": sd,
        "t_stat": t_stat,
        "p_value": p_val,
        "cohens_dz": cohens_dz,
    }


def wilcoxon_paired_test(scores_a: np.ndarray, scores_b: np.ndarray) -> dict[str, float]:
    """Two-sided Wilcoxon signed-rank test with matched-pairs rank-biserial correlation."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    diff = a - b
    nz = diff[diff != 0.0]
    if len(nz) == 0:
        return {"w_stat": 0.0, "p_value": 1.0, "rank_biserial": 0.0}
    res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    ranks = stats.rankdata(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0]))
    w_minus = float(np.sum(ranks[nz < 0]))
    total_rank_sum = float(np.sum(ranks))
    r_rb = (w_plus - w_minus) / total_rank_sum if total_rank_sum > 0 else 0.0
    return {
        "w_stat": float(res.statistic),
        "p_value": float(res.pvalue),
        "rank_biserial": float(r_rb),
    }


def compare_model_pairs(
    df_all: pd.DataFrame,
    pairs: list[tuple[str, str, str]],
    n_train: float,
    n_test: float,
    metrics: tuple[str, ...] = ("accuracy", "roc_auc", "f1"),
) -> pd.DataFrame:
    """Run paired Nadeau-Bengio & Wilcoxon tests with Holm-Bonferroni correction across pairs."""
    records = []
    strict = df_all[df_all["protocol"] == "strict"].copy()

    for label, model_a, model_b in pairs:
        sub_a = strict[strict["model"] == model_a].sort_values("split")
        sub_b = strict[strict["model"] == model_b].sort_values("split")
        assert (sub_a["split"].to_numpy() == sub_b["split"].to_numpy()).all(), (
            f"Splits do not align for {model_a} vs {model_b}"
        )
        for metric in metrics:
            sa = sub_a[metric].to_numpy()
            sb = sub_b[metric].to_numpy()
            nb = nadeau_bengio_ttest(sa, sb, n_train=n_train, n_test=n_test)
            wx = wilcoxon_paired_test(sa, sb)
            records.append(
                {
                    "comparison": label,
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "mean_a": float(np.mean(sa)),
                    "std_a": float(np.std(sa, ddof=1)),
                    "mean_b": float(np.mean(sb)),
                    "std_b": float(np.std(sb, ddof=1)),
                    "mean_diff_a_minus_b": nb["mean_diff"],
                    "nb_t_stat": nb["t_stat"],
                    "nb_p_raw": nb["p_value"],
                    "cohens_dz": nb["cohens_dz"],
                    "wilcoxon_w": wx["w_stat"],
                    "wilcoxon_p_raw": wx["p_value"],
                    "rank_biserial": wx["rank_biserial"],
                }
            )

    out = pd.DataFrame(records)
    # Apply Holm-Bonferroni within each metric family
    out["nb_p_holm"] = 1.0
    out["wilcoxon_p_holm"] = 1.0
    out["nb_sig_0_05"] = False
    out["wilcoxon_sig_0_05"] = False
    for metric in metrics:
        mask = out["metric"] == metric
        if mask.sum() > 0:
            _, p_nb_corr, _, _ = multipletests(out.loc[mask, "nb_p_raw"], alpha=0.05, method="holm")
            _, p_wx_corr, _, _ = multipletests(out.loc[mask, "wilcoxon_p_raw"], alpha=0.05, method="holm")
            out.loc[mask, "nb_p_holm"] = p_nb_corr
            out.loc[mask, "wilcoxon_p_holm"] = p_wx_corr
            out.loc[mask, "nb_sig_0_05"] = p_nb_corr < 0.05
            out.loc[mask, "wilcoxon_sig_0_05"] = p_wx_corr < 0.05
    return out


def corrupt_training_data(
    X_tr: pd.DataFrame,
    corruption_type: str,
    rate: float,
    seed: int = SEED,
) -> pd.DataFrame:
    """Corrupt ONLY the training dataframe cells (noise or missing values).

    Note: feature std for Gaussian noise is computed exclusively from X_tr.
    """
    rng = np.random.default_rng(seed)
    X_c = X_tr.copy().astype(float)
    n_rows, n_cols = X_c.shape
    mask = rng.random((n_rows, n_cols)) < rate
    arr = X_c.to_numpy(copy=True)

    if corruption_type == "missing":
        arr[mask] = np.nan
    elif corruption_type == "noise":
        col_stds = np.nanstd(arr, axis=0)
        col_stds = np.where(col_stds == 0.0, 1.0, col_stds)
        noise = rng.normal(0.0, col_stds, size=(n_rows, n_cols))
        arr[mask] = arr[mask] + noise[mask]
    else:
        raise ValueError(f"Unknown corruption_type: {corruption_type}")

    return pd.DataFrame(arr, columns=X_tr.columns, index=X_tr.index)


def run_corruption_experiment(
    X: pd.DataFrame,
    y: pd.Series,
    model_specs: list[tuple[str, str, str, dict[int, dict[str, Any]]]],
    rates: tuple[float, ...] = (0.0, 0.10, 0.20),
    corruption_types: tuple[str, ...] = ("noise", "missing"),
    n_folds_limit: int | None = None,
    treat_chol_zero: bool = True,
    add_missing_indicator: bool = True,
    cache_file: str | Path | None = None,
    seed: int = SEED,
) -> pd.DataFrame:
    """Evaluate models under clean vs 10%/20% training-only noise and missingness.

    model_specs: list of (display_name, model_key, family, fold_params_dict)
    """
    if cache_file is not None and Path(cache_file).exists():
        return pd.read_csv(cache_file)

    splits = get_outer_splits(X, y)
    if n_folds_limit is not None:
        splits = splits[:n_folds_limit]

    import time

    rows = []
    for ctype in corruption_types:
        for rate in rates:
            if rate == 0.0 and ctype != corruption_types[0]:
                continue
            cond_label = "clean" if rate == 0.0 else f"{ctype}_{int(rate*100)}pct"
            for disp_name, model_key, family, fold_params in model_specs:
                for k, (tr, te) in enumerate(splits):
                    X_tr_raw, y_tr = X.iloc[tr], y.iloc[tr]
                    X_te, y_te = X.iloc[te], y.iloc[te]
                    if rate > 0.0:
                        X_tr = corrupt_training_data(X_tr_raw, ctype, rate, seed=seed + k)
                    else:
                        X_tr = X_tr_raw

                    params = fold_params[k]
                    est = build_estimator_from_params(model_key, params, seed=seed)
                    pipe = make_enhanced_pipeline(
                        est,
                        treat_chol_zero=treat_chol_zero,
                        add_missing_indicator=add_missing_indicator,
                        scale=True,
                    )
                    set_all_seeds(seed)
                    t0 = time.time()
                    pipe.fit(X_tr, y_tr)
                    dt = time.time() - t0
                    row, _ = compute_metrics_row(
                        "D1", disp_name, family, cond_label, k, pipe, X_tr, y_tr, X_te, y_te, dt
                    )
                    row["corruption_type"] = "none" if rate == 0.0 else ctype
                    row["corruption_rate"] = float(rate)
                    rows.append(row)

    df = pd.DataFrame(rows)
    if cache_file is not None:
        Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_file, index=False)
    return df
