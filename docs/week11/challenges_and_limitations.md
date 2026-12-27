# Week 11: implementation challenges and methodological limitations

Owner: Houssem Langar (point 6). Numbers come from `D10/D10.ipynb`, `D11/D11.ipynb` and `results/D10.csv`, `results/D11.csv`.

## Problems in the reference paper

| # | Problem | Consequence | What we do |
|---|---|---|---|
| 1 | The evaluation protocol is incomplete. The paper mentions train, validation and test sets and a 5-fold GridSearchCV, but no split proportions and no seed. | Table 3 cannot be reproduced exactly. | We run two explicit protocols: strict (15 splits) and paper-like (one 80/20 split, our assumption). |
| 2 | Duplicate rows are not mentioned. | On D10, 632 of 951 rows are copies; on D8, 269 of 520. The same row can be in train and test. | Duplicates are removed before any split in the strict protocol. |
| 3 | Accuracy is given without standard deviation. | A gap of 2 or 3 points cannot be judged. | Mean ± std over 15 splits, and paired tests. |
| 4 | "Best count" counts ties as wins. | On D7 and D12 every variant scores 100%, so every variant wins. | Report ranks and significance tests instead. |
| 5 | The three stacking variants are not defined (base models, meta-model, folds). | Our stacks can differ from theirs. | Our definitions are written in `src/models.py`. |
| 6 | Reference [26], cited for D1, describes another dataset (Z-Alizadeh Sani). Found by Maram. | The origin of D1 is unclear. | We use the Kaggle file named in our plan. |

## Problems in the data

| Dataset | Problem | What we do |
|---|---|---|
| D10 | Only 319 of 951 labelled rows are different. The file repeats itself: 72% of the rows are identical to the row 238 lines before. This looks like a table pasted several times, not like patients who gave the same answers by chance. | Strict protocol on the 319 rows (team rule R3). Week 12 confirms it: the file is 238 patients written 4 times, see `docs/week12/d10_four_copies.md`. |
| D10 | After removing duplicates, 19 pairs of patients have the same answers but opposite labels. | Nothing can separate them, so 100% accuracy is impossible. Week 12 shows that they are copies of one patient whose label changed. |
| D10 | Messy text ("no", " no", "Low"/"low", one "o"), one missing label, 12 men with pregnancies. | Text cleaned in `load_d10`; the row without a label is dropped; the pregnancy values are kept and reported. |
| D10 | `RegularMedicine` can be a consequence of diabetes (patients take medicine because they are diagnosed). | Kept to follow the paper; tested without it in week 12. |
| D4 | `time` (length of follow-up) reveals the outcome. | Same type of leak as above, to check with Iram. |
| D11 | Almost clean: 5 duplicates in 1151 rows, no missing value. | Used as the control dataset of the duplicates study. |

## Problems in the implementation

- **Three variants do not exist in scikit-learn.** Dagging, Random Subspace and LogitBoost are our own code or an equivalent built from `BaggingClassifier`.
- **LogitBoost needs numerical protection.** The response `z = (y - p) / (p(1 - p))` explodes when `p` is near 0 or 1, so `z` is clipped to [-4, 4] and the weights have a minimum.
- **Two members wrote a LogitBoost.** The first version of this branch used depth-3 trees without shrinkage. The shared module uses stumps with learning rate 0.5. All 16 models now come from the shared module, so datasets can be compared; the first version is kept for an ablation in week 12.
- **Stacking is expensive.** Multi-Level Stacking trains stacks inside stacks. It is by far the slowest of the 16 models (see `fit_time` in the CSV).
- **The ANN is weak on D10.** With early stopping it keeps only about 25 patients for validation, stops too soon and predicts "healthy" for almost everybody (recall 0.10).
- **No tuning yet.** The paper tuned with GridSearchCV; week 11 uses fixed values. Some gaps can come from this.
- **Kaggle files need a login**, so the download cannot be automated.

## Observations on D10 and D11

On D10, the best strict accuracy is 82.4% (LogitBoost), and the same models jump to 88 to 97% when duplicates are kept. We believe the reason is that most test rows then have their exact copy in the training set.

On D11, 13 of the 15 variants are within 5 points of the paper in the strict protocol and the ranking is similar for the top group (stacking first). Dagging (-7.7 points) and Decision Tree (-5.5) are the exceptions; both are single or small trees that depend a lot on tuning.

One result we do **not** reproduce with the week-11 protocols: the paper reports exactly 85% for 13 of 15 variants on D10. Our strict results are lower (75 to 82%) and our paper-like results are higher (88 to 97%).

*Update from week 12:* on the 238 real patients, 13 of our 15 variants are between 82 and 86%, close to the paper. The strict protocol was too severe because modified copies, some with the opposite label, stayed in the 319 rows.
