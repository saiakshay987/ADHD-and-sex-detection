"""Step 2 of B phase 2b: outputs/submission.csv from the frozen final model, and results/B_submission_check.md.

    C_CACHE_DIR=~/.cache/b_phase2_tangent python -m experiments.B.SUBMIT

The model is fitted on all train-dev children (fit_final); the Kaggle TEST children are only predicted. The held-out
children are never loaded. When data/raw/SAMPLE_SUBMISSION.xlsx is not present the comparison with it is reported as
not done (the check function runs it as soon as the file exists).
"""
from __future__ import annotations

import warnings

import pandas as pd

from src import ensemble, features, results
from src.config import RESULTS_DIR, ROOT_DIR, SAMPLE_SUBMISSION_PATH

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def main():
    sub = ensemble.make_submission("outputs/submission.csv")
    model = sub.attrs["model"]
    checks = ensemble.check_submission(sub)
    ya, ys = features.get_labels(features.train_dev_ids())
    oof = results.load_oof(ensemble.FINAL_EXP_ID)
    rates = pd.DataFrame([
        {"set": "train-dev truth (970)", "ADHD": ya.mean(), "female": ys.mean()},
        {"set": "FINAL out-of-fold predictions (970)", "ADHD": oof["pred_adhd"].mean(), "female": oof["pred_sex"].mean()},
        {"set": f"TEST predictions ({len(sub)})", "ADHD": sub["ADHD_Outcome"].mean(), "female": sub["Sex_F"].mean()},
    ])
    ok = lambda v: "not checked" if v is None else ("pass" if v else "FAIL")  # noqa: E731
    md = ["# Submission check (B phase 2b)", "",
          f"`outputs/submission.csv`: {len(sub)} test children, columns {list(sub.columns)}. The frozen final model "
          "(`ensemble.fit_final`, fitted on the 970 train-dev children) predicts the Kaggle TEST children; the held-out "
          "children were not loaded. Thresholds: "
          f"ADHD {model.t_adhd_:.2f}, Sex {model.t_sex_:.2f} (tuned on the inner out-of-fold probabilities of the train-dev "
          "children).", "",
          "| Check | Result |", "|---|---|"] + [f"| {k} | {ok(v)} |" for k, v in checks.items()] + [""]
    if not SAMPLE_SUBMISSION_PATH.exists():
        md += [f"**`{SAMPLE_SUBMISSION_PATH.relative_to(ROOT_DIR)}` is not on this machine** (`data/raw` is empty), so the row "
               "count, id set, column names and order could NOT be compared with the sample submission. Rows are in the order "
               "of the cached test feature files. Run `ensemble.check_submission(pd.read_csv('outputs/submission.csv'))` "
               "where the sample file exists before uploading.", ""]
    md += ["Predicted rates next to the training rates:", "", rates.round(3).to_markdown(index=False), "",
           "The predicted ADHD rate is far above the prevalence already out-of-fold (the weighted F1 rewards predicting ADHD, and "
           "the control children are the hardest to separate); the female rate is also above the prevalence. The Phase 1 summary "
           "notes that the competition test children come from a different site and period, so the test rates need not match "
           "the training rates.", ""]
    (RESULTS_DIR / "B_submission_check.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
