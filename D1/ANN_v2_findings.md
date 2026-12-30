# ANN v2 Findings on D1 Heart Disease (`feature/d1-ann-v2`)

All metrics below are computed under the strict protocol (`918` deduplicated rows, `RepeatedStratifiedKFold(5, 3, random_state=42)`, `seed=42`, all preprocessing and tuning fitted strictly inside the training fold). All new outputs are stored in `results/D1_ann_v2/`.

---

## 1. Step 0: Reference Reproduction (`results/D1_ann_v2/step0_reproduction_summary.csv`)
- `PyTorch ANN (Optuna TPE, 15 trials)`: Accuracy `0.8610 ± 0.0262`, ROC-AUC `0.9203 ± 0.0169`
- `Enhanced ANN (5-Seed Ensemble)`: Accuracy `0.8609 ± 0.0214`, ROC-AUC `0.9228 ± 0.0167`
- `CatBoost (untuned)`: Accuracy `0.8773 ± 0.0211`, ROC-AUC `0.9325 ± 0.0181`

All three references matched `results/D1_extended/summary_ann_enhanced.csv` to `0.0000`.

---

## 2. Step 1: Inner-CV Error Analysis & Learning Curves (`results/D1_ann_v2/step1_*.csv`)
Evaluated strictly on Fold 0's outer training set (`734` rows, 5-fold inner CV):
- `val_loss` reaches `0.3667` at epoch `53` and `val_roc_auc` peaks at `0.9198` at epoch `47`, with a small train/val accuracy gap (`86.5%` vs `85.4%`).
- Out-of-fold error breakdown: `33` cases (`4.5%`) are `ANN_wrong_CB_right` vs `20` (`2.7%`) `CB_wrong_ANN_right`. Among `ANN_wrong_CB_right` cases, `66.7%` have borderline ANN probabilities (`p ∈ [0.35, 0.65]`).
- **Hypothesis:** Rather than severe overfitting, the baseline MLP may suffer from an **underfitting / smoothness bias** on mixed discrete-categorical and continuous clinical features.

---

## 3. Step 2: Single-Change Ablation Study (Nested Inner CV, 15 Folds)

**Fixed decision rule:** Retain a variant iff mean inner `log_loss` decreases AND improves in `>= 10 / 15` outer folds vs `Base ANN (64-32 SiLU)` (`3,137` params, inner `log_loss = 0.3615 ± 0.0139`, `acc = 0.8558 ± 0.0075`, `roc_auc = 0.9182 ± 0.0062`).

| Variant | Params | Inner Log-Loss (± std) | Δ Log-Loss | Wins (/15) | Inner Acc (± std) | Inner AUC (± std) | Time (s) | Retained? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Base ANN (64-32 SiLU)` | 3,137 | `0.3615 ± 0.0139` | — | — | `0.8558 ± 0.0075` | `0.9182 ± 0.0062` | 151.1 | Reference |
| **`a`: + CatEmb (`d=4`, train-only vocab)** | — | **`0.3416 ± 0.0201`** | **`-0.0199`** | **13/15** | **`0.8694 ± 0.0070`** | **`0.9247 ± 0.0075`** | 140.1 | **Yes** |
| `b1`: + NumEmb (PLE-16, `d=8`) | — | `0.3677 ± 0.0195` | `+0.0062` | 6/15 | `0.8594 ± 0.0095` | `0.9167 ± 0.0074` | 108.4 | **No** |
| `b2`: + NumEmb (Periodic-8, `d=8`) | — | `0.3760 ± 0.0229` | `+0.0145` | 2/15 | `0.8599 ± 0.0089` | `0.9145 ± 0.0074` | 160.1 | **No** |
| **`d1`: + Label Smoothing (`0.05`)** | — | **`0.3596 ± 0.0120`** | **`-0.0020`** | **11/15** | `0.8567 ± 0.0076` | `0.9189 ± 0.0057` | 115.4 | **Yes** |
| `d2`: + Weight Averaging (SWA, start=15) | — | `0.3615 ± 0.0146` | `-0.00004` | 7/15 | `0.8549 ± 0.0072` | `0.9184 ± 0.0062` | 218.0 | **No** |
| `c1`: ResNet (`d=64`, 2 blocks) | 18,177 | `0.3736 ± 0.0240` | `+0.0121` | 5/15 | `0.8508 ± 0.0091` | `0.9143 ± 0.0082` | 215.1 | **No** |
| `c2`: TabM (`k=8`, `64-32`) | 5,456 | `0.3702 ± 0.0194` | `+0.0087` | 4/15 | `0.8537 ± 0.0079` | `0.9154 ± 0.0073` | 128.7 | **No** |
| **`e1`: 10-Seed Ensemble** | 3,137 | **`0.3513 ± 0.0126`** | **`-0.0102`** | **13/15** | `0.8598 ± 0.0060` | `0.9211 ± 0.0060` | 971.9 | **Yes** |
| `e2`: 20-Seed Ensemble | 3,137 | `0.3509 ± 0.0129` | `-0.0106` | 14/15 | `0.8602 ± 0.0070` | `0.9211 ± 0.0062` | 1942.4 | Rejected vs `e1` (8/15) |

*Note on negative results:* Numerical embeddings (`b1`, `b2`) slightly increased accuracy but degraded log-loss and AUC, leading to the hypothesis of over-parameterization on `~490` inner-training rows. SWA (`d2`), ResNet (`c1`), and TabM (`c2`) all failed the inner log-loss rule, and 20 seeds (`e2`) only beat 10 seeds (`e1`) on `8/15` folds for double the CPU cost.

---

## 4. Step 3: Sequential Combination & 50-Trial Optuna Tuning (Inner CV)
- **Sequential combination (`results/D1_ann_v2/step3_combo_summary.csv`):**
  - `a` (CatEmb, 1 seed): `0.3416` log-loss
  - `a + d1` (CatEmb + LS 0.05): `0.3417` log-loss (`5/15` wins vs `a`) → **`d1` rejected**
  - `a + e1` (CatEmb + 10 seeds): **`0.3295`** log-loss (`13/15` wins vs `a`, AUC `0.9294`) → **`a + e1` retained**
- **50-trial Optuna TPE minimizing inner `log_loss` (`results/D1_ann_v2/step3_optuna_inner_summary.csv`):**
  - `CatBoost (Optuna 50, no cat_features)`: inner log-loss `0.3236 ± 0.0140`, acc `0.8712`, AUC `0.9317` (`1,795 s`)
  - `CatBoost (Optuna 50, with cat_features)`: inner log-loss `0.3255 ± 0.0152`, acc `0.8735`, AUC `0.9308` (`11,003 s`)
  - `ANN v2 (a+e1, Optuna 50, 1-seed inner)`: inner log-loss `0.3264 ± 0.0145`, acc `0.8721`, AUC `0.9310` (`2,840 s`)

---

## 5. Step 4: Frozen External Test Evaluation (`results/D1_ann_v2/step4_external_summary.csv`)

| Model | Log-Loss | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Gap (Train-Test) | Fit Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ANN v2 (`a+e1`, Optuna 50, 10 seeds)** | **0.3251** | 0.8711 | 0.8709 | 0.9029 | 0.8859 | 0.9332 | **0.9379** | 2.75 pts | 25.95 |
| CatBoost (Optuna 50, `with cat_features`) | 0.3254 | 0.8762 | 0.8712 | 0.9128 | 0.8911 | **0.9335** | 0.9362 | 5.26 pts | 4.09 |
| CatBoost (Optuna 50, `no cat_features`) | 0.3254 | **0.8787** | 0.8749 | **0.9128** | **0.8930** | 0.9327 | 0.9338 | 5.34 pts | **0.92** |
| CatBoost (untuned, ref) | 0.3266 | 0.8773 | **0.8752** | 0.9095 | 0.8915 | 0.9325 | 0.9341 | 9.29 pts | 1.99 |
| Enhanced ANN (5-Seed Ensemble, ref) | 0.3541 | 0.8609 | 0.8644 | 0.8899 | 0.8763 | 0.9228 | 0.9246 | 2.17 pts | 19.00 |
| PyTorch ANN (Optuna TPE, ref) | 0.3628 | 0.8610 | 0.8608 | 0.8951 | 0.8771 | 0.9203 | 0.9202 | 2.29 pts | 119.55 |

- **Statistical tests (`results/D1_ann_v2/step4_stats_comparison.csv`):**
  - `ANN v2` vs `PyTorch ANN (ref)`: `log_loss` `-0.0378` (Wilcoxon `p_holm = 0.00092`, NB `p_holm = 0.0837`), `roc_auc` `+0.0129` (Wilcoxon `p_holm = 0.00889`, NB `p_holm = 0.1787`), `accuracy` `+0.0102` (Wilcoxon `p_holm = 0.1140`, NB `p_holm = 0.9090`).
  - `ANN v2` vs `Enhanced ANN (5-Seed, ref)`: `log_loss` `-0.0290` (Wilcoxon `p_holm = 0.00464`), `roc_auc` `+0.0104` (Wilcoxon `p_holm = 0.01343`).
  - `ANN v2` vs all three CatBoost models: no statistically significant difference on `log_loss`, `accuracy`, `roc_auc`, or `f1` after Holm correction (`Wilcoxon p_holm >= 0.0603`, `NB p_holm >= 0.8661`).

---

## 6. Methodological Limitations
1. **Accuracy gain is not statistically significant:** Although accuracy rose from `0.8610` to `0.8711` (`+1.02` pts), the difference is not statistically significant after Holm–Bonferroni correction (`Wilcoxon p_holm = 0.1140`).
2. **No comparison is significant under Nadeau–Bengio:** Because the `5×3` repeated CV splits share overlapping training sets, the conservative Nadeau–Bengio corrected t-test yields `p_holm >= 0.0837` across every tested pair and metric.
3. **PR-AUC was not statistically tested:** PR-AUC (`0.9379` for `ANN v2`) is reported descriptively only.
4. **No significant difference from CatBoost does not mean equivalence:** Failing to reject the null hypothesis against CatBoost is not statistical proof of equivalence; CatBoost remains `0.51–0.76` pts higher in mean accuracy at lower fit time.
5. **Selection across all 15 folds:** Variants (`a`, `e1`) were selected using the aggregate inner-CV rule across all 15 outer folds, so external test scores may be slightly optimistic.
6. **Confounded improvement factors over the old ANN:** The gain over `PyTorch ANN (Optuna TPE, ref)` combines categorical embeddings (`a`), 10-seed ensembling (`e1`), and a larger Optuna budget (`50` trials optimizing `log_loss` vs `15` trials optimizing `roc_auc`).
