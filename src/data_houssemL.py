"""Dataset loaders for D10 and D11 (Houssem Langar).

Team rule R2: load_dataset -> X, y with 1 = disease, 0 = healthy.
These loaders do the CLEANING only (text, target, duplicates). Imputation
and scaling are done inside the Pipeline (R4), fitted on the train only.

Print the number of lines at each cleaning step so the notebook can show
how much data each step keeps.
"""

import numpy as np
import pandas as pd
from scipy.io.arff import loadarff
from pathlib import Path

# Paths are resolved from THIS file so that notebooks (which run from their
# own folder) and scripts (which run from the repo root) both work.
_ROOT = Path(__file__).resolve().parents[1]
D10_PATH = str(_ROOT / "D10" / "data" / "diabetes_dataset__2019.csv")
D11_PATH = str(_ROOT / "D11" / "data" / "messidor_features.arff")

# Text columns of D10 (everything that is not numeric, target included).
D10_TEXT_COLUMNS = [
    "Age", "Gender", "Family_Diabetes", "highBP", "PhysicallyActive",
    "Smoking", "Alcohol", "RegularMedicine", "JunkFood", "Stress",
    "BPLevel", "Pdiabetes", "UriationFreq", "Diabetic",
]
# Column names kept exactly as in the CSV (typos included, per team rule).
D10_NUMERIC_COLUMNS = ["BMI", "Pregancies"]
D10_PATIENTS = 238   # real number of patients in D10 (952 lines = 4 copies)


def load_d10(remove_duplicates=True, path=D10_PATH, verbose=True):
    """Load D10 (Kaggle diabetes-dataset-2019) and return X, y.

    Cleaning steps, in order (each one is printed when verbose=True):
      1. text columns: strip + lower (merges Low/low, " no"/no, ...);
      2. drop rows with missing Diabetic;
      3. encode Diabetic: yes -> 1, no -> 0;
      4. RegularMedicine "o" -> "no" (assumed typo, noted in the notebook);
         Pdiabetes "0" is KEPT as its own category (936/952 lines, not a typo);
      5. remaining NaN (BMI, Pregancies, Pdiabetes) are left in X and
         imputed later inside the Pipeline (median / most_frequent);
      6. exact duplicates removed AFTER text cleaning when
         remove_duplicates=True (protocol "strict", R3). For the
         "paper-like" protocol (R6) pass remove_duplicates=False.
    """
    df = pd.read_csv(path)
    n0 = len(df)
    if verbose:
        print(f"[D10] lines read                    : {n0}")

    # 1. normalise the text: strip + lower on every text column
    for c in D10_TEXT_COLUMNS:
        df[c] = df[c].astype(str).str.strip().str.lower()
        # keep real missing values as NaN, not the string "nan"
        df[c] = df[c].replace({"nan": np.nan})

    # 2. drop the lines with no target
    df = df[df["Diabetic"].isin(["yes", "no"])].copy()
    if verbose:
        print(f"[D10] after dropping missing target : {len(df)}")

    # 3. encode the target: 1 = disease, 0 = healthy (R2)
    df["Diabetic"] = (df["Diabetic"] == "yes").astype(int)

    # 4. one-letter typo in RegularMedicine; "0" in Pdiabetes is kept
    df["RegularMedicine"] = df["RegularMedicine"].replace({"o": "no"})

    # 5. NaN (BMI, Pregancies, Pdiabetes) left on purpose -> Pipeline

    # 6. exact duplicates, AFTER the text cleaning (R3)
    if remove_duplicates:
        before = len(df)
        df = df.drop_duplicates().copy()
        if verbose:
            print(f"[D10] duplicates removed             : {before - len(df)}")
            print(f"[D10] lines after deduplication      : {len(df)}")

    y = df["Diabetic"]
    X = df.drop(columns=["Diabetic"])
    return X, y


def load_d10_patients(path=D10_PATH):
    """D10 without its hidden copies: one row per patient (238 rows).

    The 952 lines of the file are 4 consecutive blocks of 238 lines, and line i
    of every block describes the same patient: the four copies never differ by
    more than 3 of the 18 columns (docs/week12/d10_four_copies.md). Removing
    EXACT duplicates leaves 319 rows because of these small differences.

    Each value is the most frequent one among the 4 copies (first copy if tied).
    Returns X, y, all_rows: all_rows is the full cleaned table with the
    columns "patient" and "block", used to split by patient.
    """
    df = pd.read_csv(path)
    for c in D10_TEXT_COLUMNS:
        df[c] = df[c].str.strip().str.lower()
    df["RegularMedicine"] = df["RegularMedicine"].replace({"o": "no"})
    df["patient"] = np.arange(len(df)) % D10_PATIENTS
    df["block"] = np.arange(len(df)) // D10_PATIENTS

    def most_frequent(values):
        values = values.dropna()
        counts = values.value_counts()
        return next((v for v in values if counts[v] == counts.max()), np.nan)

    one = df.drop(columns="block").groupby("patient").agg(most_frequent)
    y = (one["Diabetic"] == "yes").astype(int)
    return one.drop(columns="Diabetic"), y, df


def load_d11(remove_duplicates=True, path=D11_PATH, verbose=True):
    """Load D11 (UCI Diabetic Retinopathy Debrecen, .arff) and return X, y.

    1151 lines, 19 numeric features, target = Class (1 = disease).
    The .arff stores the target as bytes (b'0' / b'1'): we decode it.
    Exact duplicates (5) are removed when remove_duplicates=True.
    """
    raw, _meta = loadarff(path)
    df = pd.DataFrame(raw)
    if verbose:
        print(f"[D11] lines read                    : {len(df)}")

    # decode byte strings (e.g. b'1') into int
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: int(v.decode()) if isinstance(v, bytes) else v)

    # target: last column, 1 = disease (R2)
    y = df["Class"].astype(int)
    X = df.drop(columns=["Class"])

    if remove_duplicates:
        before = len(X)
        mask = ~X.duplicated(keep="first")
        X, y = X[mask], y[mask]
        if verbose:
            print(f"[D11] duplicates removed             : {before - len(X)}")
            print(f"[D11] lines after deduplication      : {len(X)}")

    return X, y
