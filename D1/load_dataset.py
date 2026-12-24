"""D1 dataset loader (Heart Disease Comprehensive)."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).resolve().parent / "data" / "heart_statlog_cleveland_hungary_final.csv"


def load_dataset(name: str = "D1", drop_duplicates: bool = True):
    """Return X (features), y (1 = disease, 0 = healthy)."""
    if name != "D1":
        raise NotImplementedError(name)
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Download it and place it in D1/data/."
        )
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]
    y = df.pop("target").astype(int)
    X = df
    if drop_duplicates:
        keep = ~pd.concat([X, y], axis=1).duplicated()
        X, y = X[keep], y[keep]
    return X.reset_index(drop=True), y.reset_index(drop=True)


def make_pipeline(model):
    """Imputer + scaler fitted on the training fold only."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])
