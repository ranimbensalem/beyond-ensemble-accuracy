# D10 is 238 patients written four times

The Kaggle file has 952 lines, and 952 = 4 x 238. If we cut it into 4 consecutive blocks of 238 lines, line *i* of every block describes the same patient:

| Check | Result |
|---|---|
| Patients whose 4 copies are identical | 160 of 238 |
| Patients whose copies differ in 1 column | 69 |
| Patients whose copies differ in 2 or 3 columns | 9 |
| Patients whose copies differ in more than 3 of the 18 columns | 0 |

*(Text is compared after removing spaces and capitals. "Differ in 1 column" means that the two most different copies differ in 1 column.)*

## What changes between the copies

| Column | Patients concerned | Type of change |
|---|---|---|
| `Pregancies` | 42 | value missing in one copy, filled in the others |
| `Diabetic` (the label) | 23 | 22 switch between yes and no, 1 is missing in one copy |
| `BMI` | 10 | missing or different value |
| `Family_Diabetes` | 6 | different answer |
| `Pdiabetes` | 6 | different or missing answer |
| `RegularMedicine` | 1 | different answer |

The other 12 columns never change. `results/week12/d10_copies.csv` holds the full table, built by `copies_table()` in `week12/leakage.py`.

## Why it matters

1. **Removing exact duplicates is not enough.** It leaves 319 rows, but still 238 patients: 81 rows are slightly modified copies. A copy can still be in train while its twin is in test, sometimes with the opposite label.
2. **The real sample size is 238**, not 952. Every accuracy published on this file with a random split was measured mostly on patients that the model had already seen.

## What we do

`load_d10_patients()` in `src/data_houssemL.py` keeps one row per patient. Each value is the most frequent one among the 4 copies (the first copy decides a tie). This gives 238 patients, 177 healthy and 61 diabetic. All week-12 experiments use this version. The week-11 results stay on 319 rows because they follow team rule R3.

## What we do not know

We cannot say who made the copies or why. The original article may have used a different file. Our statement is only about the file available on Kaggle that we downloaded.

## How to check it in one minute

```python
import pandas as pd
df = pd.read_csv("D10/data/diabetes_dataset__2019.csv").astype(str)
df = df.apply(lambda c: c.str.strip().str.lower())
a, b = df.iloc[238:476].values, df.iloc[476:714].values   # blocks 2 and 3
print((a == b).all(axis=1).mean())    # 0.91: 91% of the lines are identical
print((a != b).sum(axis=1).max())     # never more than 2 columns differ
```
