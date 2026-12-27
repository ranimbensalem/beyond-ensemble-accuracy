"""Run every week-12 experiment, then the figures: python -m week12.run_all"""
import time

from week12 import figures, improvements, leakage, robustness, tuning, xai

for step in (leakage, tuning, robustness, improvements, xai, figures):
    t0 = time.perf_counter()
    step.main()
    print(f"{step.__name__:22} done in {time.perf_counter() - t0:.0f}s", flush=True)
