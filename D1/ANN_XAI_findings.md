# Enhanced ANN & Explainable AI Findings (D1 Heart Disease)

All metrics below are computed from saved result files under the strict protocol (`918` deduplicated rows, `RepeatedStratifiedKFold(5, 3, random_state=42)`, all preprocessing fitted strictly inside the training fold, `seed=42`).

---

## Stage 0: Baseline Reproduction
- **Hypothesis:** Re-running the untouched `run_experiments.py` on D1 reproduces the reference strict accuracies within `0.001`.
- **Result:** CatBoost `0.8773 ± 0.0211`, Random Forest `0.8671 ± 0.0188`, XGBoost `0.8547 ± 0.0205`, LightGBM `0.8526 ± 0.0212`, untuned MLP (Sklearn) `0.8308 ± 0.0284`, Decision Tree `0.7861 ± 0.0347` (from `results/D1.csv`, `max_ref_err = 0.0004`).
- **Interpretation:** Removing the `272` exact duplicates (`22.9%` of the `1,190` raw rows) and moving scaling inside CV folds prevents patient memorization across train/test splits. Under defaults, tree ensembles achieve `2.2–4.6` percentage points higher accuracy than Sklearn's default `MLPClassifier` (`83.08%`), which stops prematurely or underfits without tuned regularization and `cholesterol=0` handling. This establishes an honest, leak-free starting point for Stage 1.

---

## Stage 1: Equal-Budget Nested CV (Optuna TPE vs Random Search)
- **Hypothesis:** Tuning a PyTorch tabular ANN (architecture, activation, dropout, weight decay, BatchNorm, optimizer, learning rate, cosine/plateau schedule, inner early stopping) alongside `cholesterol=0` handling via Optuna TPE will substantially close the gap with tree ensembles and outperform Random Search at the same `15`-trial budget per outer fold (`StratifiedKFold(3)` inner CV optimizing `roc_auc`).
- **Result** (`results/D1_extended/summary_ann_enhanced.csv`):
  - `CatBoost` (untuned): `0.8773 ± 0.0211`, F1 `0.8915`, ROC-AUC `0.9325`
  - `CatBoost (Optuna TPE)`: `0.8758 ± 0.0201`, F1 `0.8902`, ROC-AUC `0.9323`
  - `Stacking (ANN+CB+RF+LGBM)`: `0.8751 ± 0.0235`, F1 `0.8908`, ROC-AUC `0.9317`
  - `XGBoost (Optuna TPE)`: `0.8733 ± 0.0202`, F1 `0.8879`, ROC-AUC `0.9318` (vs untuned `0.8547 ± 0.0205`)
  - `Random Forest (Optuna TPE)`: `0.8729 ± 0.0213`, F1 `0.8882`, ROC-AUC `0.9288` (vs untuned `0.8671 ± 0.0188`)
  - `LightGBM (Optuna TPE)`: `0.8697 ± 0.0217`, F1 `0.8843`, ROC-AUC `0.9290` (vs untuned `0.8526 ± 0.0212`)
  - `PyTorch ANN (Optuna TPE)`: `0.8610 ± 0.0262`, F1 `0.8771`, ROC-AUC `0.9203`
  - `Enhanced ANN (5-Seed Ensemble)`: `0.8609 ± 0.0214`, F1 `0.8763`, ROC-AUC `0.9228`
  - `PyTorch ANN (Random Search)`: `0.8591 ± 0.0273`, F1 `0.8753`, ROC-AUC `0.9197`
  - `MLP (Untuned Sklearn)`: `0.8308 ± 0.0284`, F1 `0.8478`, ROC-AUC `0.8987`
- **Interpretation:** PyTorch ANN tuning + `cholesterol=0` handling lifts ANN performance by `+3.01` accuracy points (`83.08% -> 86.10%`) and `+2.16` ROC-AUC points (`0.8987 -> 0.9203`), surpassing untuned XGBoost (`85.47%`) and untuned LightGBM (`85.26%`). Optuna TPE (`86.10%`) edges out equal-budget Random Search (`85.91%`, `+0.18` pts, not significant, $p = 0.824$) while converging more consistently on `silu` (`47%`), `64_32` (`40%`), `adamw` (`53%`), `cosine` (`60%`), and `dropout` median `0.20` (`results/D1_extended/tuning_params_stability.csv`). However, under equal tuning budgets, all four tuned tree ensembles (`86.97–87.58%`) still outperform the tuned ANN (`86.10%`), because D1 is a small (`734` training rows/fold), mixed discrete-ordinal tabular dataset (`ST slope`, `chest pain type`, `exercise angina`) where axis-aligned splits fit threshold interactions more sample-efficiently than smooth MLP hyperplanes. Notice also that CatBoost's defaults are already near-optimal on D1 (`87.73%` untuned vs `87.58%` TPE), whereas XGBoost (`+1.86` pts) and LightGBM (`+1.71` pts) benefit substantially from regularization tuning.

---

## Ablation Study (`results/D1_extended/ablation_ann.csv`)
- **Hypothesis:** Each design component (`cholesterol=0` missingness handling, regularization + early stopping, architecture capacity, seed ensembling, and stacking) contributes measurably to ANN accuracy, calibration, or variance reduction.
- **Result** (mean ± std across 15 outer folds):
  - `Abl0: Minimal PyTorch` `(64,)`, no reg/early-stop, no chol=0: `0.8559 ± 0.0261`, ROC-AUC `0.9207`
  - `Abl1a: + chol=0 only` (median imputation + indicator): `0.8609 ± 0.0266`, ROC-AUC `0.9221` (`+0.51` pts)
  - `Abl1b: + reg & early_stop only` (dropout `0.25`, `wd=1e-3`, BN, cosine): `0.8573 ± 0.0267`, ROC-AUC `0.9214` (train acc drops `91.0% -> 87.7%`)
  - `Abl2: + chol=0 + reg (shallow 64)`: `0.8602 ± 0.0236`, ROC-AUC `0.9209`
  - `Abl2b: + arch medium (128, 64)`: `0.8595 ± 0.0196`, ROC-AUC `0.9235`
  - `Abl2c: + arch deep (128, 64, 32)` (`gelu`): `0.8638 ± 0.0271`, F1 `0.8795`, ROC-AUC `0.9238`
  - `Abl1c: Tuned (no chol=0)`: `0.8537 ± 0.0271` vs `Abl3: + Tuned Arch (Optuna TPE, with chol=0)`: `0.8610 ± 0.0262` (`+0.72` pts from `chol=0`)
  - `Abl4: + 5-Seed Ensemble`: `0.8609 ± 0.0214`, ROC-AUC `0.9228`, PR-AUC `0.9246`
  - `Abl5: + Stacking(cv=5)` (ANN + CB + RF + LGBM -> LR): `0.8751 ± 0.0235`, F1 `0.8908`, ROC-AUC `0.9317`
- **Interpretation:** Treating `cholesterol=0` as `NaN` with training-fold median imputation and a binary missing indicator is the single highest-value domain fix (`+0.51` pts on minimal ANN; `+0.72` pts between tuned no-chol and tuned with-chol), because `172` rows (`18.7%`) encode missing cholesterol as `0`, creating an extreme artificial outlier at the low end of the distribution AND an informative missingness pattern (likely cohort-specific origin). Regularization + inner early stopping cuts train-test overfitting gap from `5.4` pts (`91.0% - 85.6%`) down to `1.7` pts (`87.7% - 86.0%`). Averaging `5` ANN seeds preserves mean accuracy (`86.09%`) while slashing cross-fold standard deviation by `18%` (`0.0262 -> 0.0214`) and raising ROC-AUC (`0.9204 -> 0.9228`), so we retain both `cholesterol=0` handling and regularization/multi-seed stabilization. Adding ANN inside `StackingClassifier(cv=5)` reaches `87.51%`, matching tuned CatBoost (`87.58%`) but not surpassing it.

---

## Statistical Hypothesis Tests (`results/D1_extended/stats_comparison.csv`)
- **Hypothesis:** Enhanced ANN significantly outperforms untuned MLP, while any gap relative to tuned CatBoost will be tested conservatively via Nadeau–Bengio corrected t-test and Wilcoxon signed-rank with Holm–Bonferroni correction across 7 paired comparisons.
- **Result** (Accuracy across 15 paired splits; ROC-AUC in parentheses):
  - `PyTorch ANN (Optuna TPE)` vs `MLP (Untuned Sklearn)`: `+3.01` pts (`d_z = 1.29`), Nadeau–Bengio `p_raw = 0.0380` (`p_holm = 0.2659`), Wilcoxon `p_raw = 0.0022` (`p_holm = 0.0155`, `W = 0.0`, rank-biserial `r = 1.0`). ANN wins on **all 15 splits** in accuracy (`ROC-AUC +2.16` pts, Wilcoxon `p_holm = 0.0043`).
  - `PyTorch ANN (Optuna TPE)` vs `CatBoost (Optuna TPE)`: `-1.49` pts (`d_z = -0.78`), Nadeau–Bengio `p_raw = 0.1863` (`p_holm = 0.7453`), Wilcoxon `p_raw = 0.0110` (`p_holm = 0.0440`, `r = -0.77`). For ROC-AUC: `-1.20` pts, NB `p_raw = 0.0346` (`p_holm = 0.2078`), Wilcoxon `p_holm = 0.0021`.
  - `PyTorch ANN (Optuna TPE)` vs `PyTorch ANN (Random Search)`: `+0.18` pts (`p_nb = 0.8239`, `p_wx = 0.5297`, not significant).
  - `Stacking (ANN+CB+RF+LGBM)` vs `CatBoost (Optuna TPE)`: `-0.07` pts (`p_nb = 0.8985`, `p_wx = 0.7982`, not significant).
- **Interpretation:** Because `5×3` repeated CV splits share overlapping training sets, the Nadeau–Bengio corrected t-test penalizes effective degrees of freedom by `(1/15 + 0.25) = 0.317`, making it much more conservative than paired Wilcoxon. Even so, the improvement of the Enhanced ANN over untuned MLP is consistent across every single split (`W = 0.0`, Wilcoxon `p_holm = 0.0155`). Conversely, the Enhanced ANN does **not** beat the best ensemble (`CatBoost (Optuna TPE)`): it trails by `-1.49` accuracy points (`-1.20` AUC points), which is statistically significant under Wilcoxon (`p_holm = 0.0440` for accuracy, `0.0021` for AUC) though non-significant for accuracy under the conservative Nadeau–Bengio test (`p_holm = 0.7453`).

---

## Training-Only Corruption Robustness (`results/D1_extended/robustness_corruption.csv`)
- **Hypothesis:** Regularized PyTorch ANN (dropout, weight decay, BatchNorm/early stopping) will degrade gracefully under `10%` and `20%` training-only Gaussian noise and MCAR missingness relative to tuned CatBoost.
- **Result** (Clean held-out test accuracy `mean ± std` / ROC-AUC):
  - `Enhanced ANN`: Clean `0.8610 ± 0.0262` (AUC `0.9203`) -> Noise 10%: `0.8609 ± 0.0234` (`-0.01` pts) -> Noise 20%: `0.8606 ± 0.0253` (`-0.04` pts) -> Missing 10%: `0.8504 ± 0.0210` (`-1.06` pts) -> Missing 20%: `0.8442 ± 0.0227` (`-1.68` pts).
  - `CatBoost (Optuna TPE)`: Clean `0.8758 ± 0.0201` (AUC `0.9323`) -> Noise 10%: `0.8744 ± 0.0169` (`-0.14` pts) -> Noise 20%: `0.8747 ± 0.0199` (`-0.11` pts) -> Missing 10%: `0.8696 ± 0.0204` (`-0.62` pts) -> Missing 20%: `0.8566 ± 0.0166` (`-1.92` pts).
- **Interpretation:** Both models show near-zero degradation under `10–20%` random training cell Gaussian noise (`-0.04` pts ANN vs `-0.11` pts CatBoost), demonstrating that weight decay + dropout + early stopping effectively smooth out isolated feature noise in the ANN. Under `20%` training missingness (imputed via training-fold medians), CatBoost still retains higher absolute accuracy (`85.66%` vs `84.42%`), but the ANN loses slightly less accuracy from its clean baseline (`-1.68` pts vs `-1.92` pts). This occurs because median imputation injects repeated constant values into tree split thresholds, whereas the ANN distributes representation smoothly across correlated clinical features.

---

## Stage 2: Explainable AI (Enhanced ANN vs CatBoost vs Random Forest)

### Global Importance & Agreement (`results/D1_extended/xai_global_importance.csv`, `results/D1_extended/xai_agreement.csv`)
- **Hypothesis:** Despite architectural differences (smooth neural activations vs axis-aligned trees), all three models rely on the primary physiological predictors of coronary artery disease (ST slope, chest pain type, exercise angina, oldpeak) when evaluated strictly on held-out folds.
- **Result:**
  - **Top 5 by SHAP share (%):**
    - `Enhanced ANN`: `ST slope` (`26.7%`), `chest pain type` (`14.0%`), `exercise angina` (`11.5%`), `sex` (`10.1%`), `cholesterol_missing` (`9.2%`), `oldpeak` (`8.9%`).
    - `CatBoost`: `ST slope` (`25.8%`), `chest pain type` (`17.9%`), `exercise angina` (`9.0%`), `sex` (`8.7%`), `oldpeak` (`8.6%`), `cholesterol_missing` (`6.6%`).
    - `Random Forest`: `ST slope` (`28.4%`), `chest pain type` (`17.5%`), `exercise angina` (`12.1%`), `oldpeak` (`8.8%`), `max heart rate` (`6.8%`), `sex` (`6.1%`), `cholesterol_missing` (`6.1%`).
  - **Agreement:**
    - `Enhanced ANN (SHAP)` vs `CatBoost (SHAP)`: Spearman $\rho = 0.993$, Kendall $\tau = 0.970$, Top-3 overlap `100%`, Top-5 overlap `80%`.
    - `Enhanced ANN (SHAP)` vs `Random Forest (SHAP)`: $\rho = 0.909$, $\tau = 0.818$, Top-3 overlap `100%`, Top-5 overlap `60%`.
    - `CatBoost (SHAP)` vs `Random Forest (SHAP)`: $\rho = 0.930$, $\tau = 0.848$, Top-3 overlap `100%`, Top-5 overlap `80%`.
    - `SHAP` vs `Permutation` within model: $\rho = 0.923$ (ANN), $0.881$ (CatBoost), $0.860$ (RF).
- **Interpretation:** Agreement between the Enhanced ANN and CatBoost is remarkably high ($\rho = 0.993$), with all three models ranking `ST slope`, `chest pain type`, and `exercise angina` as their exact Top-3 features. This aligns directly with cardiology: flat/downsloping ST segments (`ST slope >= 2`), asymptomatic angina (`chest pain type = 4`), exercise-induced angina, ST depression (`oldpeak`), male `sex`, and blunted `max heart rate` are hallmark indicators of myocardial ischemia. Notably, `cholesterol_missing` ranks `#5` in ANN SHAP (`9.2%`) and `#2` in ANN permutation importance (`+0.0205`), confirming that zero-cholesterol rows carry strong cohort-level predictive signal (likely reflecting a sub-cohort with higher disease prevalence) rather than pure physiological cholesterol levels (`cholesterol` itself ranks near the bottom at `2.2–3.3%`).

### Local Explanations (`results/D1_extended/xai_local_patients.csv`, `D1/figures/xai_local_*.png`)
- **Result** (4 held-out patients from Repeat 0):
  - **TP (Patient `#477`, target `1`):** `ANN p=0.999`, `CB p=0.985`. Both SHAP & LIME highlight `ST slope=3`, `cholesterol_missing=1`, `chest pain type=4`, `oldpeak=2.0`, `exercise angina=1`.
  - **TN (Patient `#65`, target `0`):** `ANN p=0.00005`, `CB p=0.008`. Both highlight `ST slope=1` (upsloping), `chest pain type=2`, `sex=0` (female), `oldpeak=0.0`.
  - **FP (Patient `#556`, target `0`):** `ANN p=0.998`, `CB p=0.980`, `RF p=0.971`. A `75`-year-old male with `chest pain type=4`, `resting bp s=160`, `cholesterol=310`, `exercise angina=1`, `oldpeak=2.0`, `ST slope=3`.
  - **FN (Patient `#516`, target `1`):** `ANN p=0.007`, `CB p=0.118`, `RF p=0.124`. `68`-year-old male with `ST slope=0.0` (rare uncoded/zero value), `oldpeak=0.0`, `exercise angina=0`, `chest pain type=3`.
- **Interpretation:** Local SHAP waterfalls and LIME rules agree strongly on individual patients across ANN and CatBoost. In the FP case (`#556`), every classical risk factor is severely elevated, indicating either negative angiography despite severe symptomatic presentation or label noise that no tabular model using these 11 features can separate. In the FN case (`#516`), `ST slope=0.0` sits below the upsloping (`1`) category and dominates both models' negative log-odds (`-0.475` ANN SHAP, `-1.430` CatBoost SHAP), revealing vulnerability to anomalous zero-coding in `ST slope`.

### Error Analysis (`results/D1_extended/xai_error_analysis.csv`)
- **Result** (across `2,754` out-of-fold evaluations / `918` patients):
  - `All_3_right`: `2,276` (`82.64%`, `793` unique patients).
  - `All_3_wrong`: `259` (`9.40%`, `100` unique patients; `positive_target_rate = 0.386`, meaning `61.4%` are false positives with elevated `resting bp s = 133.1`, `age = 55.7`, `oldpeak = 0.94`).
  - `ANN_wrong_CB_right`: `107` (`3.89%`, `67` unique patients; lower `zero_chol_rate = 0.093`, higher `max heart rate = 152.1`, milder `chest pain type = 2.84`, lower `oldpeak = 0.69`).
  - `CB_wrong_ANN_right`: `66` (`2.40%`, `47` unique patients; higher `zero_chol_rate = 0.167`, lower `max heart rate = 139.6`, higher `oldpeak = 1.07`).
- **Interpretation:** Over `82.6%` of evaluations are mutually correct and `9.4%` are mutually wrong (`100` patients), meaning model disagreement affects only `~6.3%` of cases. CatBoost's net advantage (`107` vs `66` disagreements) concentrates in milder/borderline patients with higher `max heart rate` (`152.1` vs `139.6`) and non-zero cholesterol (`90.7%`), where decision trees isolate sharp multi-feature threshold pockets better than the ANN's global linear projections.

### Reliability, Stability & Correlated Features (`results/D1_extended/xai_stability.csv`, `results/D1_extended/xai_correlated_features.csv`)
- **Result:**
  - Fold-to-fold SHAP rank stability (15 outer folds): Random Forest `ρ = 0.975` (`τ = 0.930`), CatBoost `ρ = 0.956` (`τ = 0.864`), Enhanced ANN `ρ = 0.905` (`τ = 0.775`). Permutation stability is lower (`ρ = 0.793–0.808`).
  - Seed-to-seed SHAP stability across 5 ANN training seeds (Fold 0): `ρ = 0.945`, `τ = 0.842`.
  - Strongest feature correlations in D1: `oldpeak`–`ST slope` (`r = 0.520`), `exercise angina`–`ST slope` (`r = 0.448`), `exercise angina`–`oldpeak` (`r = 0.445`), `chest pain type`–`exercise angina` (`r = 0.438`), `max heart rate`–`exercise angina` (`r = -0.392`).
- **Interpretation:** Tree SHAP rankings are slightly more fold-stable (`0.956–0.975`) than ANN SHAP (`0.905`) because the ANN's tuned hyperparameters (`arch`, `dropout`, `use_batch_norm`) vary slightly per outer fold, whereas SHAP is consistently more stable than permutation importance (`0.905–0.975` vs `0.793–0.808`). Because `oldpeak`, `ST slope`, `exercise angina`, and `max heart rate` share moderate correlations (`|r| = 0.37–0.52`), permutation importance underweights redundant correlates (e.g., `max heart rate` drops to `0.002–0.006` ROC-AUC drop when `ST slope` and `exercise angina` remain unpermuted) and marginal `KernelExplainer` perturbations can visit slightly off-manifold combinations. **Crucial epistemic boundary:** SHAP, LIME, and permutation importance describe **how a specific fitted model maps inputs to predictions**; they **cannot prove clinical causality**, cannot distinguish physiological markers from dataset-collection artifacts (`cholesterol_missing`), and are sensitive to correlated predictors.

---

## Limitations
1. **Sample size (`N = 918`):** Small tabular cohorts inherently favor axis-aligned gradient-boosted trees and yield ~2% fold-to-fold standard deviation, limiting statistical power under conservative Nadeau–Bengio tests.
2. **Trial budget (`15` Optuna trials × `3` inner folds):** Chosen for equal fairness within a `~25`-minute laptop CPU budget; larger budgets (`50–100` trials) could refine hyperparameters slightly, though the small gap between Random Search (`85.91%`), TPE (`86.10%`), and fixed `(128,64,32)` (`86.38%`) suggests the ANN ceiling on these 11 features is near `86–86.5%`.
3. **Categorical integer encoding:** `chest pain type` (`1–4`), `resting ecg` (`0–2`), and `ST slope` (`0–3`) are standardized as numeric variables (matching the baseline pipeline); nominal one-hot encoding for the ANN was omitted to keep 1-to-1 feature alignment in XAI.
4. **Cohort/dataset artifact in `cholesterol=0` and `ST slope=0`:** `cholesterol_missing` acts as a strong predictive indicator (`9.2%` ANN SHAP share), indicating missingness-not-at-random across the merged Statlog/Cleveland/Hungary/Swiss sub-cohorts rather than pure biology.
5. **Single dataset (D1):** Findings apply strictly to D1 Heart Disease and do not generalize automatically to larger or higher-dimensional datasets (e.g., imaging/text or `N > 10,000` tabular benchmarks).
