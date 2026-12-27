# Updated research plan after week 11

Owner: Houssem Langar. The last column says where the work was done for D10 and D11.

## What week 11 changed

1. Duplicates matter more than the choice of the model on D10. They became a research question of their own.
2. Differences between good models are about as large as the standard deviation, so every comparison now needs a paired test.
3. The ANN fails on D10 with its default settings, so tuning comes before any conclusion about ANN against ensembles.

## Week 12

| Task | Question | Method | Files |
|---|---|---|---|
| Duplicates study (new) | How much accuracy do copies create, and can we predict it? | D10 with copies removed, kept or grouped; D11 with artificial copies | `week12/leakage.py` |
| Tuning | Grid, Random or Optuna? Is tuning worth it? | Nested CV, same budget of 16 trials for each method | `week12/tuning.py` |
| Robustness | Which models survive noise, missing values and wrong labels? | Test noise, erased test cells, flipped training labels | `week12/robustness.py` |
| ANN inside stacking | Does an MLP add useful diversity? | Stack with and without MLP on the same 15 splits | `week12/improvements.py` |
| CatBoost and LogitBoost | Native text columns? Ordered boosting? Shrinkage? | Ablations on the same 15 splits | `week12/improvements.py` |
| XAI | Which features decide, and do the methods agree? | SHAP, LIME, permutation importance, error analysis | `week12/xai.py` |
| Meta-learner (whole team) | Can the features of a dataset predict a good algorithm? | Needs the `results.csv` of all 8 datasets | not started: only D6, D10 and D11 have results in the repository |

Rules kept from week 11: seed 42, same strict splits, everything learned on the training fold only.

## Week 13

- Merge the 8 `results.csv`, then the Friedman test and the CD diagram (Ranim).
- Add the other datasets to the report and the slides.
- Rehearsal: each member explains a part made by somebody else.

## Risks

| Risk | Answer |
|---|---|
| A dataset is not finished in time | The report states which datasets are covered; the comparison is made on those. |
| Tuning takes too long | Budget of 16 trials, 4 models, 2 datasets. |
| Too few datasets for the meta-learner | Present it as future work instead of training it on 3 points. |
