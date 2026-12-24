# Beyond Ensemble Accuracy

Reproduction and extension of Mahajan et al. (2024), *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets*, Health and Technology 14:597-613.

On each dataset we run the 15 ensemble models of the paper (bagging, boosting, stacking) and add an ANN.

## Structure

```
src/
  models.py      the 15 ensemble models + ANN (shared, same for everybody)
  evaluate.py    protocols, metrics, save_results() (shared)
D1/ D2/ D4/ D6/ D8/ D9/ D10/ D11/
  data/          the dataset file (NOT pushed to Git)
  Dx.ipynb       load, explore, run all models, compare with the paper
results/
  Dx.csv         the results of each dataset (D1.csv, D2.csv, ...)
```

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Datasets

| Folder | Dataset | Source |
|---|---|---|
| D1 | Heart Disease (Comprehensive) | https://www.kaggle.com/datasets/sid321axn/heart-statlog-cleveland-hungary-final |
| D2 | Heart Disease (Cleveland) | https://archive.ics.uci.edu/dataset/45/heart+disease |
| D4 | Heart Failure Clinical Records | https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records |
| D6 | Indian Liver Patient (ILPD) | https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset |
| D8 | Early Stage Diabetes Risk | https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset |
| D9 | Pima Indians Diabetes | https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database |
| D10 | Diabetes Dataset 2019 | https://www.kaggle.com/datasets/tigganeha4/diabetes-dataset-2019 |
| D11 | Diabetic Retinopathy Debrecen | https://archive.ics.uci.edu/dataset/329/diabetic+retinopathy+debrecen |

Put the downloaded file in the `data/` folder of the dataset.

---

## D9 — Pima Indians Diabetes (Houssem Chammem, branch `houssem-chammem`)

### Install

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Get the dataset

Download `diabetes.csv` from Kaggle:
<https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database>

Place the file at `D9/data/diabetes.csv`.

### Run experiments

```bash
# From the repo root:
python D9/run_experiments.py
```

This produces `results/D9.csv` (columns: dataset, model, family,
protocol, split, accuracy, precision, recall, f1, roc_auc, pr_auc, fit_time,
train_accuracy).

### Generate analysis plots and gap table

```bash
python D9/analysis.py
```

Outputs written to `results/`:
- `D9_mlp_vs_best_ensemble.png` — MLP vs best ensemble on accuracy and F1
- `D9_training_time.png` — mean training time per model
- `D9_paper_gap.csv` — gap vs Table 3 of Mahajan et al. (2024)

Also writes `D9/D9_interpretation.txt` with observations.

### Preprocessing notes (D9 known issue)

Columns `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI`
contain zeros that are biologically impossible in a living adult; these are
hidden missing values.  `D9/load_dataset.py` converts them to `NaN` before
any train/test split.  Exact duplicate rows are removed at load time (strict
protocol only).  Imputation (median) is performed inside the pipeline on
training data only — no information leaks across the CV fold boundary.

### Models added (Houssem Chammem)

| Name | Family | Key parameters |
|------|--------|----------------|
| XGBoost | Boosting | 300 trees, max_depth=3, learning_rate=0.1, seed=42 |
| LightGBM | Boosting | 300 trees, learning_rate=0.05, seed=42 |
| ANN (MLP) | ANN | hidden=(64,32), alpha=1e-3, early_stopping=True, seed=42 |

All wrapped in `Pipeline([SimpleImputer(median), StandardScaler, model])`.

### Experiment log

See `D9/experiment_log.md` for a full record of run parameters and notes.

---

## D1 — Heart Disease (Comprehensive) (Maram, branch `feature/d1-ann-xai`)

### Environment (tested with Python 3.12)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# Optional: install CPU-only PyTorch first to avoid downloading CUDA wheels
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch>=2.16.0

pip install -r requirements.txt
```

Exact tested versions are locked in `D1/requirements-lock.txt`.

### Get the dataset

Download `heart_statlog_cleveland_hungary_final.csv` from Kaggle:
<https://www.kaggle.com/datasets/sid321axn/heart-statlog-cleveland-hungary-final>

Place the file at `D1/data/heart_statlog_cleveland_hungary_final.csv`.

### Run Stage 0 (16 baseline models) & EDA

```bash
python D1/run_experiments.py
python D1/analyse.py
```

Produces `results/D1.csv`, Stage 0 summaries in `results/D1_extended/`, and plots in `D1/figures/`.

### Run Stage 1–3 (Enhanced PyTorch ANN, Nested CV Tuning, XAI & Verification)

```bash
# Stage 1: Smoke test (2 outer folds, 3 Optuna trials) & full 15-fold Nested CV
python D1/run_ann_enhanced.py --smoke-test
python D1/run_ann_enhanced.py --n-trials 15 --inner-splits 3

# Stage 2: Smoke test & full 15-fold Explainable AI (SHAP, Permutation Importance, LIME)
python D1/run_xai.py --smoke-test
python D1/run_xai.py

# Stage 3: Automated Verification Suite (V1–V9)
pytest -v tests/test_verification.py
python D1/verify_all.py
```

Extended CSV outputs are written to `results/D1_extended/`, plots to `D1/figures/`, and findings to `D1/ANN_XAI_findings.md`.
