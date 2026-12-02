"""Evaluation used by everybody (same protocol, same metrics, same CSV).

This file is SHARED: do not edit it in your dataset folder; ask for a change instead.

Two protocols:
  strict      duplicates removed before splitting, imputer + scaler inside a
              Pipeline (fitted on the training fold only),
              RepeatedStratifiedKFold(5 folds, 3 repeats, random_state=42).
  paperlike   like the paper: duplicates kept, scaling on the whole dataset,
              one stratified 80/20 split.
"""

SEED = 42

# Every results.csv has exactly these columns, in this order.
COLUMNS = [
    "dataset", "model", "family", "protocol", "split",
    "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
    "fit_time", "train_accuracy",
]


def evaluate(X, y, dataset, protocol="strict"):
    """Run the 16 models on one dataset and return a DataFrame with COLUMNS.

    TODO: write the two protocols.
    """
    raise NotImplementedError("evaluation not written yet")


def save_results(df, path):
    """Check the columns and save the results to a CSV file."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df[COLUMNS].to_csv(path, index=False)
