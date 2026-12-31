# Beyond Ensemble Accuracy

**Intelligent model selection, optimization and explainable classification for disease prediction**

This project reproduces and extends the following paper:

> Mahajan et al. (2024). *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets*. Health and Technology, 14, 597-613.

The paper compares 15 ensemble models (bagging, boosting and stacking) on 16 medical datasets. We work on 8 of these datasets, check the published results with a stricter evaluation, and add an Artificial Neural Network (ANN).

## Research questions

1. Can the published results be reproduced, and how much do they depend on the evaluation protocol?
2. Is an ANN competitive with ensemble models on small medical datasets?
3. Can tuning, network averaging and learning from an ensemble model improve the ANN?
4. Are the models robust, do they generalize, and can their predictions be explained?

## Datasets

The data files are not stored in the repository. Download each file and put it in the `data/` folder of its dataset, with the file name given here.

| Folder | Dataset | File name in `data/` | Source |
|---|---|---|---|
| D1 | Heart Disease (Comprehensive) | `heart_statlog_cleveland_hungary_final.csv` | [Kaggle](https://www.kaggle.com/datasets/sid321axn/heart-statlog-cleveland-hungary-final) |
| D2 | Heart Disease (Cleveland), CSV version with 303 rows and a `target` column | `heart.csv` | [UCI (original data)](https://archive.ics.uci.edu/dataset/45/heart+disease) |
| D4 | Heart Failure Clinical Records | `heart_failure_clinical_records_dataset.csv` | [UCI](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records) |
| D6 | Indian Liver Patient (ILPD) | `ILPD.csv` | [UCI](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset) |
| D8 | Early Stage Diabetes Risk | `diabetes_data_upload.csv` | [UCI](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset) |
| D9 | Pima Indians Diabetes | `diabetes.csv` | [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) |
| D10 | Diabetes Dataset 2019 | `diabetes_dataset__2019.csv` | [Kaggle](https://www.kaggle.com/datasets/tigganeha4/diabetes-dataset-2019) |
| D11 | Diabetic Retinopathy Debrecen | `messidor_features.arff` | [UCI](https://archive.ics.uci.edu/dataset/329/diabetic+retinopathy+debrecen) |

## Models

| Family | Models |
|---|---|
| Bagging | Classical Bagging, Decision Tree, Dagging, Random Forest, Extra Trees, Random Subspace |
| Boosting | Classical Boosting, AdaBoost, CatBoost, XGBoost, LightGBM, LogitBoost |
| Stacking | Classical, Two-Level and Multi-Level Stacking |
| Our extension | ANN (multi-layer perceptron) |

## Evaluation

| | Strict protocol (ours) | Paper-like protocol |
|---|---|---|
| Duplicate rows | Removed before splitting | Kept |
| Imputation and scaling | Learned on the training part only | Learned on the whole dataset |
| Test | 5-fold cross-validation repeated 3 times (15 tests) | One 80/20 split |

The strict protocol avoids data leakage. Comparing the two protocols shows how much the evaluation method changes the scores.

Metrics: accuracy, precision, recall, F1-score, ROC-AUC, PR-AUC and training time. ROC-AUC is the main metric because the classes are not balanced.

## Results

Mean ROC-AUC with the strict protocol, before any tuning of the ANN:

| Dataset | Best ensemble | ROC-AUC | ANN ROC-AUC |
|---|---|---|---|
| D1 | CatBoost | 0.933 | 0.899 |
| D2 | Extra Trees | 0.915 | 0.852 |
| D4 | CatBoost | 0.913 | 0.838 |
| D6 | Multi-Level Stacking | 0.751 | 0.615 |
| D8 | CatBoost | 0.977 | 0.889 |
| D9 | CatBoost | 0.837 | 0.832 |
| D10 | Classical Stacking | 0.912 | 0.662 |
| D11 | Multi-Level Stacking | 0.811 | 0.731 |

All 15 ensembles were compared on every dataset except D9, where 4 were compared. The D10 file contains 238 patients written four times, so the D10 scores use one row per patient. With only the exact duplicates removed (319 rows), the best ensemble reaches 0.880 and the ANN 0.593 (`results/D10.csv`). Details are in `docs/week12/d10_four_copies.md`.

### Improving the ANN

The ANN was improved on every dataset. Mean ROC-AUC on the same 15 tests:

| Dataset | First ANN | Improved ANN | Gain | Best ensemble |
|---|---|---|---|---|
| D1 | 0.899 | **0.933** | +0.034 | 0.933 (CatBoost) |
| D2 | 0.852 | **0.921** | +0.068 | 0.915 (Extra Trees) |
| D4 | 0.838 | **0.917** | +0.079 | 0.913 (CatBoost) |
| D6 | 0.615 | **0.749** | +0.134 | 0.751 (Multi-Level Stacking) |
| D8 | 0.889 | **0.957** | +0.068 | 0.977 (CatBoost) |
| D9 | 0.832 | **0.839** | +0.006 | 0.837 (CatBoost) |
| D10 | 0.662 | **0.890** | +0.228 | 0.912 (Classical Stacking) |
| D11 | 0.731 | **0.783** | +0.052 | 0.811 (Multi-Level Stacking) |

- **D1:** PyTorch network with learned embeddings for the categorical features, tuning, handling of missing cholesterol values, and an average of 10 networks. It is level with CatBoost, the difference is not significant. The study is in `D1/ANN_v2_findings.md`. The explainability study was done on the previous version of this network (ROC-AUC 0.923): its SHAP values agree strongly with those of CatBoost, and both rank ST slope, chest pain type and exercise angina first (`D1/ANN_XAI_findings.md`).
- **D2:** same method as D4, each feature is cut into intervals and weighted, and 10 networks are averaged. It has a higher mean score than Extra Trees, but the difference is not significant. The most important features are `ca`, `thal` and `cp`. The study is in `D2/D2_week13.ipynb`.
- **D4:** each feature is cut into intervals and weighted, and 10 networks are averaged. The result is level with CatBoost, the difference is not significant. The study is in `D4/D4_week13.ipynb`.
- **D6:** log transform, tuning, and an average of 20 networks that also learn from an Extra Trees model. It is level with Multi-Level Stacking, the difference is not significant. The study is in `D6/D6.ipynb`.
- **D8:** training without early stopping, and an average of 10 networks. CatBoost keeps the best score. The study is in `D8/D8_ann_xai.ipynb`.
- **D9:** three hidden layers and calibrated probabilities. The result is level with CatBoost. The scripts are in `D9/`.
- **D10 and D11:** training without early stopping. Tuning with Optuna reaches 0.896 on D10 and 0.805 on D11, measured on 10 tests. The study is summarized in `docs/week12/results_summary.md`.

### Robustness and explainability

| Dataset | Robustness | Most important features |
|---|---|---|
| D1 | With 20% of the training values missing, the ANN loses 1.7 points of accuracy and CatBoost 1.9 | ST slope, chest pain type, exercise angina |
| D2 | The ANN loses the least with noisy values (0.006 of ROC-AUC) | `ca`, `thal`, `cp` |
| D4 | Logistic Regression loses the least. Without the follow-up time, the ANN falls from 0.917 to 0.800 | Follow-up time, serum creatinine, ejection fraction |
| D6 | With 50% of the values missing, the ANN keeps the best ROC-AUC (0.709) | Direct bilirubin, SGPT, albumin |
| D8 | Not tested | Polyuria |
| D9 | Not tested | Glucose, BMI, age |
| D10 | With 50% of the values missing, CatBoost falls from 0.909 to 0.811 | Regular medicine, age, family history |
| D11 | With 50% of the values missing, Classical Stacking falls from 0.810 to 0.595 | Microaneurysms, exudates |

The features are ranked with SHAP values, or with permutation importance on D2 and D4. They describe an ANN on D1, D2, D4, D6, D8 and D9, and CatBoost on D10 and D11. On D1, D8 and D9, an earlier version of the ANN is explained, not the final one.

## Repository structure

```
src/            shared code: models, data loading, evaluation protocols
D1/ ... D11/    one folder per dataset, with its notebook or scripts, and a data/ folder
D1/figures/     figures for D1 (models, robustness and XAI)
D6/results/     tuning, robustness, augmentation and XAI results for D6
results/        results of the models on each dataset (CSV files and figures)
results/D1_extended/   tuning, statistics, robustness and XAI results for D1
week12/         D10 and D11 study: duplicates, tuning, robustness, improvements and XAI
results/week12/ results and figures of this study
results/D1_ann_v2/     step by step study of the final ANN on D1
D2/week12_results/   ANN comparison, tuning and XAI results for D2
D4/week12_results/   ANN comparison, tuning, robustness and XAI results for D4
configs/        settings of the D10 and D11 study
docs/           notes on the limits, the D10 copies and the D10/D11 results
tests/          automatic checks of the D1 study (data leakage, tuning and XAI)
```

Each results file has one row per model and test split.

## Installation

Python 3.12 was used.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

## Running the experiments

D2, D4, D6, D8, D10 and D11 use notebooks: open the notebook (for example `D6/D6.ipynb`) and run all the cells from its own folder. D1 and D9 use Python scripts.

- **D1:** the experiments are run with scripts, from the root of the repository:

```
python D1/run_experiments.py
python D1/analyse.py
python D1/run_ann_enhanced.py
python D1/run_xai.py
python D1/run_ann_v2_step0.py
python D1/run_ann_v2_step1.py
python D1/run_ann_v2_step2.py --variant a
python D1/run_ann_v2_step3_combo.py
python D1/run_ann_v2_step3_optuna.py
python D1/run_ann_v2_step4.py
pytest tests/test_verification.py
```

  The `run_ann_v2` scripts must be run in this order. Step 2 is run once for each variant (`a`, `b`, `c`, `d`, `e`). The tuning step takes several hours.

- **D6:** Part 2 reads the saved results by default. Set `RUN_AGAIN = True` to compute them again (more than 30 minutes).
- **D8:** `D8.ipynb` contains the data exploration and the first ensemble models. `D8_ann_xai.ipynb` contains the comparison of the 16 models, the ANN and the explainability analysis. The last part of this notebook also needs `diabetes_data_upload.csv` in a `data/raw/` folder at the root of the repository.
- **D9:** the experiments are run with scripts, from the root of the repository:

```
python D9/run_experiments.py
python D9/analysis.py
```

- **D10 and D11:** the notebooks run the 16 models. The complete study is run with one command, from the root of the repository:

```
python -m week12.run_all
```

All experiments use the random seed 42, unless a new set of test splits is needed.
