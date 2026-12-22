"""Shared loader + preprocessing (Iram). Usage: X, y = load_dataset("D4")."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
PAPER_N = {"D1": 1190, "D2": 303, "D4": 299, "D6": 583,
           "D8": 520, "D9": 768, "D10": 952, "D11": 1151,
           "D12": 1025, "D13": 400, "D14": 90, "D15": 400}
DATASETS = list(PAPER_N)
NAMES = {"D1": "Heart Disease (Comprehensive)", "D2": "Heart attack (Cleveland)",
         "D4": "Heart Failure", "D6": "Indian Liver (ILPD)", "D8": "Early diabetes",
         "D9": "Pima Diabetes", "D10": "Diabetes 2019",
         "D11": "Diabetic Retinopathy", "D12": "Heart Disease (Heart 1)",
         "D13": "Chronic Kidney Disease", "D14": "Kidney Stones",
         "D15": "Chronic Kidney Disease (Processed)"}
def _file(*patterns):
    for pat in patterns:
        hits = sorted(p for p in RAW.glob("*") if p.match(pat.lower()) or p.match(pat))
        hits = hits or sorted(p for p in RAW.iterdir() if pat.lower().strip("*") in p.name.lower())
        if hits:
            return hits[0]
    raise FileNotFoundError(f"No file like {patterns} in {RAW}. Run: python -m src.download_data")


def _d1():
    df = pd.read_csv(_file("heart_statlog*.csv", "heart*final*.csv"))
    df.columns = [c.strip() for c in df.columns]
    return df.drop(columns="target"), df["target"]


def _d2():
    cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
            "exang", "oldpeak", "slope", "ca", "thal", "num"]
    local_file = RAW / "heart.csv"
    if local_file.exists():
        df = pd.read_csv(local_file)
        if "target" not in df.columns:
            raise ValueError(f"{local_file} must contain a 'target' column")
        return df.drop(columns="target"), df["target"]
    df = pd.read_csv(_file("processed.cleveland*"), header=None, names=cols, na_values="?")
    return df.drop(columns="num"), (df["num"] > 0).astype(int)


def _d4(drop_time=False):
    df = pd.read_csv(_file("heart_failure*.csv"))
    if drop_time:
        df = df.drop(columns="time")
    return df.drop(columns="DEATH_EVENT"), df["DEATH_EVENT"]


def _d6():
    cols = ["Age", "Gender", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "AG", "selector"]
    local_file = RAW / "indian_liver_patient.csv"
    if local_file.exists():
        df = pd.read_csv(local_file)
        return df.drop(columns="target"), _binary_target(df["target"], positive="1")
    df = pd.read_csv(_file("*ILPD*.csv"), header=None, names=cols)
    df["Gender"] = df["Gender"].astype(str).str.strip().str.lower().map({"male": 1, "female": 0})
    return df.drop(columns="selector"), (df["selector"] == 1).astype(int)


def _d8():
    df = pd.read_csv(_file("early_stage_diabetes.csv", "diabetes_data_upload*.csv", "*early*.csv"))
    target = "target" if "target" in df.columns else "class"
    return df.drop(columns=target), _binary_target(df[target], positive="positive")


def _d9():
    candidates = sorted(
        p for p in RAW.iterdir()
        if p.is_file() and (
            "pima" in p.name.lower()
            or p.name.lower() in {"diabetes.csv", "diabetes.data", "diabetes.data.csv"}
        )
    )
    if not candidates:
        raise FileNotFoundError(f"No Pima diabetes CSV found in {RAW}. Run: python -m src.download_data")
    df = pd.read_csv(candidates[0])
    if "Outcome" not in df.columns:   # copy without header
        cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
                "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
        df = pd.read_csv(candidates[0], header=None, names=cols)
    for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        df[c] = df[c].replace(0, np.nan)      # hidden missing values
    return df.drop(columns="Outcome"), df["Outcome"]


def _d10():
    df = pd.read_csv(_file("*diabetes*2019*.csv", "diabetes_dataset*.csv"))
    df.columns = [c.strip() for c in df.columns]
    for c in df.select_dtypes(exclude=np.number):
        s = df[c].astype("string").str.strip().str.lower()
        df[c] = s.astype(object).where(s.notna(), np.nan)
    df = df[df["Diabetic"].isin(["yes", "no"])]          # drop missing labels
    y = (df["Diabetic"] == "yes").astype(int)
    return df.drop(columns="Diabetic"), y


def _d11():
    csv_file = RAW / "diabetic_retinopathy_debrecen.csv"
    if csv_file.exists():
        df = pd.read_csv(csv_file)
        return df.drop(columns="target"), _binary_target(df["target"], positive="1")
    lines = _file("messidor*.arff", "*.arff").read_text().splitlines()
    start = [i for i, l in enumerate(lines) if l.strip().lower() == "@data"][0] + 1
    rows = [l.split(",") for l in lines[start:] if l.strip() and not l.startswith("%")]
    df = pd.DataFrame(rows).apply(pd.to_numeric)
    df.columns = [f"f{i}" for i in range(df.shape[1] - 1)] + ["Class"]
    return df.drop(columns="Class"), df["Class"].astype(int)


def _d12():
    df = pd.read_csv(_file("heart1.csv"))
    return df.drop(columns="target"), df["target"]


def _d13():
    df = pd.read_csv(_file("kidney_disease.csv"))
    y = _binary_target(df["classification"], positive="ckd")
    return df.drop(columns=["id", "classification"]), y


def _d14():
    df = pd.read_csv(_file("kidney-stone-dataset.csv"))
    return df.drop(columns=["Unnamed: 0", "target"], errors="ignore"), df["target"]


def _d15():
    df = pd.read_csv(_file("new_model.csv"))
    return df.drop(columns="Class"), df["Class"]


def _binary_target(values, positive: str):
    normalized = values.astype("string").str.strip().str.lower()
    labels = normalized.eq(positive.strip().lower()).astype(int)
    if normalized.isna().any() or normalized.nunique() != 2 or labels.nunique() != 2:
        raise ValueError(f"Expected a complete binary target with positive label {positive!r}")
    return labels


_LOADERS = {
    "D1": _d1, "D2": _d2, "D4": _d4, "D6": _d6, "D8": _d8,
    "D9": _d9, "D10": _d10, "D11": _d11, "D12": _d12, "D13": _d13,
    "D14": _d14, "D15": _d15,
}


def load_dataset(name, dedup=True, **kw):
    """Return X (DataFrame), y (Series, 1=disease, 0=healthy).
    dedup=True  -> exact duplicate rows removed (strict protocol, rule R3)
    dedup=False -> raw rows kept (paper-like protocol, EDA)
    kw: D4 only -> drop_time=True removes the leaking 'time' column."""
    X, y = _LOADERS[name](**kw)
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y).astype(int), name="y")
    if dedup:
        full = pd.concat([X, y], axis=1)
        keep = ~full.duplicated().values
        X, y = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    return X, y


def make_preprocessor():
    """numeric: median imputer + StandardScaler ; text: most-frequent imputer + one-hot"""
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([
        ("num", num, make_column_selector(dtype_include=np.number)),
        ("cat", cat, make_column_selector(dtype_exclude=np.number))])


def make_pipeline(model):
    """Pipeline([imputer, scaler, model]) - fitted on the training fold only (rule R4)."""
    return Pipeline([("prep", make_preprocessor()), ("model", model)])
