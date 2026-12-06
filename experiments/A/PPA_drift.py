"""PP-A drift check (no Table 1 row): train-dev vs test inputs, from the saved EDA results.

The EDA (notebooks/00_eda.ipynb) already ran KS, chi-square and adversarial validation on the
train-dev children against the competition test inputs and saved them in outputs/eda_summary.json,
so they are reused here instead of recomputed.
"""
from src.analysis import drift_table
from src.config import RESULTS_DIR

if __name__ == "__main__":
    t = drift_table()
    t.to_csv(RESULTS_DIR / "A_drift.csv", index=False)
    print(t.groupby("test").size())
    print(t[t.test == "adversarial_auc"][["column", "statistic"]].to_string(index=False))
