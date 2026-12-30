# Frozen Step 4 Evaluation Protocol (Recorded Before External Test Evaluation)

- **Date:** 2026-12-30
- **Main Model:** `ANN v2 (a + e1, Optuna 50, 10 seeds)` — Categorical embeddings (`chest pain type`, `resting ecg`, `ST slope`) learned strictly on each training fold with `<UNK>` handling, hyperparameters selected strictly via 50-trial Optuna TPE minimizing inner 3-fold `log_loss` (`step3_optuna_params_per_fold.csv`), and final fit per outer fold using the fixed 10-seed ensemble (`[42, 143, 244, 345, 446, 547, 648, 749, 850, 951]`).
- **Main CatBoost Comparator:** `CatBoost (Optuna 50, no cat_features)` — selected as the primary CatBoost comparator because it achieved the best inner CV `log_loss` (`0.3236` vs `0.3255` with `cat_features`).
- **Secondary CatBoost Comparator:** `CatBoost (Optuna 50, with cat_features)` — also evaluated and reported at the same 50-trial budget.
- **Baseline References (from Step 0):** `PyTorch ANN (Optuna TPE)` (15 trials), `Enhanced ANN (5-Seed Ensemble)` (15 trials), `CatBoost (untuned)`.
- **External Splits:** Exact 15 splits of `RepeatedStratifiedKFold(5, 3, random_state=42)` on `918` deduplicated D1 rows.
- **Metrics:** `log_loss`, `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `pr_auc`, `fit_time`, `train_accuracy`, `train_test_gap` (`train_accuracy - accuracy`).
- **Statistical Tests:** Paired Wilcoxon signed-rank test with Holm–Bonferroni correction and Nadeau–Bengio corrected paired t-test across the 15 folds.
- **Freeze Guarantee:** No model, architecture, preprocessing, or hyperparameter may be modified after viewing external test fold results.
