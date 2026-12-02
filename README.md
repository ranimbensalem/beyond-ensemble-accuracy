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
  results.csv    the results of this dataset
results/         all results merged + statistics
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
