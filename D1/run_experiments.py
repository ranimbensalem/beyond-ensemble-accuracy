"""Stage 0 runner for D1 using shared src/models.py and src/evaluate.py."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from D1.load_dataset import load_dataset
from src.evaluate import evaluate, save_results


def main():
    models_filter = sys.argv[1:] or None
    X, y = load_dataset("D1", drop_duplicates=False)
    strict_df = evaluate(X, y, dataset="D1", protocol="strict", models=models_filter)
    paperlike_df = evaluate(X, y, dataset="D1", protocol="paperlike", models=models_filter)
    out_df = pd.concat([paperlike_df, strict_df], ignore_index=True)
    out_path = ROOT / "results" / "D1.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_results(out_df, out_path)
    print(f"Saved {len(out_df)} rows to {out_path}")


if __name__ == "__main__":
    main()
