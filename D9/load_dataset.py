"""D9 — Pima Indians Diabetes dataset loader (Houssem Chammem).

Responsibilities
----------------
1. Load the raw CSV from D9/data/.
2. Convert biologically-impossible zeros to NaN (they are hidden missing
   values, not literal measurements).
3. Remove exact duplicate rows *before* any train/test split (requirement R3).
4. Return X (feature matrix) and y (1 = diabetic, 0 = healthy).

Zero-columns rationale
----------------------
Several columns physically cannot be zero in a living adult:
  - Glucose          : fasting plasma glucose, 0 → physiologically dead
  - BloodPressure    : diastolic BP, 0 → incompatible with life
  - SkinThickness    : triceps fold, 0 → measurement artifact (≈227 rows)
  - Insulin          : 2-hour serum insulin, 0 → common test omission (≈374 rows)
  - BMI              : 0 → physically impossible for a surveyed adult

Pregnancies and DiabetesPedigreeFunction can legitimately be zero, so they
are left as-is.  Age cannot be 0 either but no such rows exist in the raw data.

Usage
-----
    from D9.load_dataset import load_dataset
    X, y = load_dataset("D9")          # path auto-detected
    X, y = load_dataset("D9", path="path/to/diabetes.csv")
"""

from __future__ import annotations

import os
import pathlib

import numpy as np
import pandas as pd

# Columns where 0 is biologically impossible and must be treated as NaN.
ZERO_AS_NAN_COLS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

# Expected column layout of the Kaggle Pima CSV
FEATURE_COLS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COL = "Outcome"


def _find_csv(dataset_id: str) -> pathlib.Path:
    """Walk up from this file to find <dataset_id>/data/*.csv."""
    here = pathlib.Path(__file__).resolve().parent          # D9/
    data_dir = here / "data"
    candidates = list(data_dir.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No CSV found in {data_dir}. "
            "Download the Pima Indians Diabetes dataset from "
            "https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database "
            "and place diabetes.csv in D9/data/."
        )
    if len(candidates) > 1:
        # Prefer a file whose name contains 'diabetes' or 'pima'
        preferred = [
            c for c in candidates
            if any(k in c.name.lower() for k in ("diabetes", "pima"))
        ]
        return preferred[0] if preferred else candidates[0]
    return candidates[0]


def load_dataset(dataset_id: str = "D9",
                 path: str | os.PathLike | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load D9, clean impossible zeros, drop duplicates, return (X, y).

    Parameters
    ----------
    dataset_id : str
        Must be "D9" (checked for safety).
    path : str or Path, optional
        Explicit path to the CSV file.  If None the file is located
        automatically inside D9/data/.

    Returns
    -------
    X : pd.DataFrame, shape (n_samples, 8)
        Feature matrix with NaN where zeros were impossible.
        Imputation is intentionally left to the pipeline so that
        no information leaks across the CV fold boundary.
    y : pd.Series, shape (n_samples,)
        Binary target: 1 = diabetic, 0 = healthy.
    """
    if dataset_id.upper() != "D9":
        raise ValueError(f"This loader is for D9 only, got '{dataset_id}'.")

    csv_path = pathlib.Path(path) if path is not None else _find_csv(dataset_id)

    df = pd.read_csv(csv_path)

    # ── Validate expected columns ────────────────────────────────────────────
    missing_cols = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"CSV is missing expected columns: {missing_cols}. "
            f"Found: {list(df.columns)}"
        )

    # ── Convert biologically-impossible zeros → NaN (R1 / known issue) ──────
    for col in ZERO_AS_NAN_COLS:
        n_zeros = (df[col] == 0).sum()
        df.loc[df[col] == 0, col] = np.nan
        if n_zeros:
            print(f"  [{col}] {n_zeros} zero(s) replaced with NaN")

    # ── Remove exact duplicate rows before any split (R3) ───────────────────
    n_before = len(df)
    df = df.drop_duplicates()
    n_after = len(df)
    n_dropped = n_before - n_after
    if n_dropped:
        print(f"  Dropped {n_dropped} exact duplicate row(s) ({n_before} → {n_after})")

    # ── Split into X and y ───────────────────────────────────────────────────
    X = df[FEATURE_COLS].reset_index(drop=True)
    y = df[TARGET_COL].reset_index(drop=True)

    print(
        f"\nD9 loaded: {len(X)} rows, {X.shape[1]} features | "
        f"positive={int(y.sum())} ({100*y.mean():.1f}%), "
        f"negative={int((y==0).sum())} ({100*(1-y.mean()):.1f}%)"
    )
    print(f"  Missing values per column after zero-imputation:\n"
          f"{X.isnull().sum().to_string()}")

    return X, y
