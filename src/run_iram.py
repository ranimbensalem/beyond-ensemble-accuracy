"""python -m src.run_iram  -> results/results_iram.csv"""
from .evaluate import run_all
from .models_iram import Dagging, random_subspace

MODELS = {"Dagging": ("Bagging", Dagging(n_chunks=10, random_state=42)),
          "Random Subspace": ("Bagging", random_subspace(42))}

if __name__ == "__main__":
    run_all(MODELS, "results/results_iram.csv")
