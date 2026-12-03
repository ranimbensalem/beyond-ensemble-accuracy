# D9 Experiment Log — Houssem Chammem

| Field          | Value |
|----------------|-------|
| Date           | 2026-12-03 |
| Author         | Houssem Chammem |
| Branch         | houssem-chammem |
| Dataset        | D9 — Pima Indians Diabetes (768 rows, 268 pos / 500 neg) |
| Result file    | results/results_houssemC.csv |

---

## Run 1 — Strict protocol

| Parameter      | Value |
|----------------|-------|
| Protocol       | strict |
| CV             | RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42) |
| Splits         | 15 |
| Preprocessing  | zeros → NaN (Glucose, BloodPressure, SkinThickness, Insulin, BMI); exact duplicates removed before split |
| Imputer        | SimpleImputer(strategy="median"), fitted on training fold only |
| Scaler         | StandardScaler, fitted on training fold only |
| Models         | XGBoost (n_estimators=300, max_depth=3, lr=0.1), LightGBM (n_estimators=300, lr=0.05), ANN/MLP (64-32, alpha=1e-3, early_stopping=True) |
| Also included  | CatBoost (300 iter, Houssem Langar), LogitBoost (100 iter, Houssem Langar) if available |
| Seed           | 42 everywhere |
| Metric         | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, fit_time, train_accuracy |
| Paper ref.     | Table 3: 71–80 % accuracy (reference midpoint 75.5 %) |

---

## Run 2 — Paper-like protocol

| Parameter      | Value |
|----------------|-------|
| Protocol       | paperlike |
| Split          | Single StratifiedShuffleSplit 80/20, random_state=42 |
| Preprocessing  | Duplicates kept; zeros kept as literals; StandardScaler fitted on FULL dataset before split |
| Imputer        | SimpleImputer(strategy="median") inside pipeline |
| Models         | Same as above |
| Notes          | Intentionally replicates paper conditions (leaky scaler, duplicates) for comparison |

---

## Notes / known issues

- Dataset source: Kaggle — Pima Indians Diabetes Database (UCI origin)
  https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
- ~374 Insulin zeros and ~227 SkinThickness zeros treated as NaN (strict run only).
- No exact duplicates found in this dataset after loading.
- CatBoost and LogitBoost contributed by Houssem Langar (branch houssem-langar);
  included in results if available in the merged models.py at run time.
- Remaining 10 ensemble models (bagging, stacking families) not yet implemented
  by any team member — their rows are absent from results_houssemC.csv.
