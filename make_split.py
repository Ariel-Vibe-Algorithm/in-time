"""Split data/tma_submissions.csv once into a fixed train set (80%) and test set (20%).

The split is by student: all rows of one student go to the same side.
Run it once. Every baseline, rule and model reads data/train.csv and data/test.csv
and never makes a new split.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
TEST_FRACTION = 0.2
DATA = Path("data")

# Read every cell as text so the rows are written back exactly as they were
# (empty cells stay empty, integers do not become 0.0).
df = pd.read_csv(DATA / "tma_submissions.csv", dtype=str, keep_default_na=False)

students = np.sort(df["id_student"].unique())
rng = np.random.default_rng(SEED)
n_test = round(len(students) * TEST_FRACTION)
test_students = set(rng.choice(students, size=n_test, replace=False))

is_test = df["id_student"].isin(test_students)
train, test = df[~is_test], df[is_test]

assert len(train) + len(test) == len(df)
assert not set(train["id_student"]) & set(test["id_student"])

train.to_csv(DATA / "train.csv", index=False)
test.to_csv(DATA / "test.csv", index=False)

for name, part in [("train", train), ("test", test)]:
    submitted = part[part["is_late"] != ""]
    late_rate = (submitted["is_late"] == "1").mean()
    print(
        f"{name}: {len(part):,} rows ({len(part) / len(df):.1%}), "
        f"{part['id_student'].nunique():,} students, late rate {late_rate:.1%}"
    )
