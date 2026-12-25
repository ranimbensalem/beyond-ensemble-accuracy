# Changelog

All changes made on top of initial baseline commit `9397ec5` (`Stage 0: initial baseline repository state`).

## Existing Files Modified
1. **`results/D1.csv` & `D1/reference_results.csv`**
   - **Why:** Integrated Stage 0 (`D1/run_experiments.py`) to use the team's shared `src/models.py` and `src/evaluate.py` (`"paperlike"` with `stratify=y`, shared model names/families, and shared `LogitBoost`/`Stacking` definitions). Because of this switch, `LogitBoost` (`+0.0149` strict acc), the 3 stacking variants (`+0.0015` to `+0.0047` strict acc), and `paperlike` (`stratify=y` vs `None`) differ from the earlier standalone `proj/` baseline. `D1/reference_results.csv` records this verified integrated Stage 0 run as a reproducibility snapshot (not proof that the results are correct) for `V4` row-by-row regression checks.
2. **`README.md`**
   - **Why:** Added exact environment installation (`requirements.txt`) and reproduction commands for Stage 0, Stage 1 (`--smoke-test` and full), Stage 2 (`--smoke-test` and full), and Stage 3 (`pytest` + `verify_all.py`). Original lines 1–6 preserved verbatim.
3. **Core baseline scripts (`src/data.py`, `src/models.py`, `src/evaluate.py`, `run_experiments.py`, `analyse.py`)**
   - **Status:** **Unmodified.** All enhancements were placed in modular new files (`src/ann.py`, `src/tuning.py`, `src/stats_and_robustness.py`, `src/xai.py`) so the 16 original models remain completely intact (`V4` regression check passes with `max_diff = 0.0`).

## New Files Created
- **`requirements.txt`**: Pinned exact package versions (`torch==2.15.0+cpu`, `optuna==5.1.0`, `shap==0.54.1`, `lime==0.2.0.1`, `statsmodels==0.15.0`, `pytest==9.2.0`, etc.).
- **`.gitignore`**: Ignores `__pycache__/`, `*.pyc`, `catboost_info/`, `.venv/`, `.pytest_cache/`.
- **`src/ann.py`**: `CholesterolZeroTransformer` (converts `cholesterol==0` to `NaN` + adds binary missing indicator inside `Pipeline`), `make_enhanced_pipeline`, `PyTorchTabularClassifier` (cloneable, sklearn-compatible PyTorch MLP with depth/width, activation, dropout, weight decay, BatchNorm, Adam/AdamW, LR schedules, inner validation early stopping, deterministic seed 42), and `SeedEnsembleANN`.
- **`src/tuning.py`**: Equal-budget Nested CV engine (`RepeatedStratifiedKFold(5, 3, random_state=42)` outer, `StratifiedKFold(3, shuffle=True, random_state=42)` inner), Optuna `TPESampler(seed=42)` and `RandomSampler(seed=42)`, outer-fold index hashing (`V5`), search spaces (`V7`), and per-fold JSON disk caching (`results/cache/`).
- **`src/stats_and_robustness.py`**: Nadeau–Bengio (2003) corrected resampled paired t-test, Wilcoxon signed-rank test, Cohen's $d_z$, rank-biserial correlation, Holm–Bonferroni multiple-comparison correction, and training-only Gaussian noise / MCAR missingness corruption evaluation.
- **`src/xai.py`**: Held-out SHAP (`TreeExplainer` for CatBoost/Random Forest; `KernelExplainer` with 40-centroid k-means training background for Enhanced ANN), held-out ROC-AUC permutation importance, rank agreement (`spearmanr`, `kendalltau`, Top-3/Top-5 overlap), LIME local explanations, and error/sanity helpers.
- **`run_ann_enhanced.py`**: Stage 1 CLI runner (`--smoke-test` and full 15-fold mode) producing `results/results_ann_enhanced.csv`, `results/summary_ann_enhanced.csv`, `results/ablation_ann.csv`, `results/tuning_params_per_fold.csv`, `results/tuning_params_stability.csv`, `results/stats_comparison.csv`, `results/robustness_corruption.csv`, `results/fairness_audit.csv`, and plots in `figures/`.
- **`run_xai.py`**: Stage 2 CLI runner (`--smoke-test` and full 15-fold mode) producing `results/xai_*.csv` and global/local SHAP + LIME plots in `figures/`.
- **`tests/test_verification.py`**: Pytest suite verifying `V1` (leakage), `V2` (label-shuffle), `V5` (nested-CV audit), and `V8` (SHAP additivity + noise-feature permutation sanity).
- **`verify_all.py`**: End-to-end `V1`–`V9` verification runner producing `results/verification_v1_v9.csv`.
- **`results/ANN_XAI_findings.md`**: Hypothesis, empirical results, and scientific interpretation for every experiment.
