"""Download local and UCI datasets into data/raw with `python -m src.download_data`."""
import io, urllib.request, zipfile
from .data import RAW

U = "https://archive.ics.uci.edu/static/public/"
FILES = {
    "processed.cleveland.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    "pima.csv": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
}
ZIPS = {"D4": U + "519/heart+failure+clinical+records.zip"}
UCI_DATASETS = {
    "liver_disorders.csv": 60,
    "indian_liver_patient.csv": 225,
    "early_stage_diabetes.csv": 529,
    "diabetic_retinopathy_debrecen.csv": 329,
}

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=60).read()


def download_uci_datasets():
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise RuntimeError(
            "The UCI repository importer is missing. Install requirements_iram.txt first."
        ) from exc

    for filename, dataset_id in UCI_DATASETS.items():
        try:
            dataset = fetch_ucirepo(id=dataset_id)
            features = dataset.data.features
            targets = dataset.data.targets
            if (
                features is None
                or targets is None
                or targets.shape[1] != 1
                or len(features) != len(targets)
                or "target" in features.columns
            ):
                raise ValueError(f"UCI dataset {dataset_id} must have aligned features and one target column")
            data = features.reset_index(drop=True).copy()
            data["target"] = targets.iloc[:, 0].reset_index(drop=True)
            data.to_csv(RAW / filename, index=False)
            print("ok  ", filename)
        except Exception as exc:
            print("FAIL", filename, exc)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        try:
            (RAW / name).write_bytes(get(url))
            print("ok  ", name)
        except Exception as exc:
            print("FAIL", name, exc)
    for dataset, url in ZIPS.items():
        try:
            zipfile.ZipFile(io.BytesIO(get(url))).extractall(RAW)
            print("ok  ", dataset)
        except Exception as exc:
            print("FAIL", dataset, exc, "-> download it manually from the UCI page and put it in data/raw/")
    download_uci_datasets()


if __name__ == "__main__":
    main()
