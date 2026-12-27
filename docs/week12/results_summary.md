# Week 12: results in one page

Data: D10 with one row per patient (238) and D11 (1146 rows). All numbers are means over test folds that the model has not seen. Tables and figures are in `results/week12/`.

| Question | Answer | Files |
|---|---|---|
| Do copies of patients change the results? | Yes. Random Forest on D10: 96% with copies, 80% after removing exact duplicates, 85% with one row per patient. Artificial copies on D11 add up to 32 points. | `leakage_*.csv`, `d10_*.csv` |
| Can the effect be predicted? | Yes for exact copies: mean error of 0.9 points on D11, without the ANN. On D10 the formula is about 3 points too high. | `leakage_*_summary.csv` |
| Is one 80/20 split enough? | No. On D11, Classical Stacking goes from 65% to 79% when only the seed changes. | `leakage_single_split.csv` |
| Is tuning useful? | Not for the ensembles (-0.8 to +1.3 points). Yes for the ANN: 72% to 86% on D10. | `tuning*.csv` |
| Which models are robust? | On D10 the single tree is the most fragile. On D11 Classical Stacking loses the most with noise and missing values. | `robustness*.csv` |
| Does an ANN help a stack? | Nothing on D10. +1.3 and +1.6 points on D11, not significant. | `improvements*.csv` |
| How to find more diabetic patients? | Class weights: recall +13.5 points for 0.7 points of accuracy. | `improvements*.csv` |
| What does the model use? | D10: regular medicine, age, family history. D11: microaneurysms, exudates. `RegularMedicine` may be a consequence of the diagnosis; without it, accuracy falls from 86% to 80%. | `xai_*.csv` |

Not done: the meta-learner. It needs the results of the 8 datasets, and the repository has 3 (D6, D10, D11).
