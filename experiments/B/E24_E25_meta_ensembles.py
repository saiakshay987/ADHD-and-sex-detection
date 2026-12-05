"""E24-meta soft voting and E25-meta stacking over the top diverse metadata families (zoo defaults, 2x, nested)."""
import pandas as pd

from experiments.B.common import save_choice, show
from src.config import RESULTS_DIR
from src.cv import run_cv
from src.ensemble import diverse_top, stacking_spec, voting_spec

if __name__ == "__main__":
    S = pd.read_csv(RESULTS_DIR / "B_zoo_summary.csv", index_col=0)
    fam = {"adhd": diverse_top(S, pd.read_csv(RESULTS_DIR / "B_zoo_corr.csv", index_col=0), "f1_adhd", k=5),
           "sex": diverse_top(S, pd.read_csv(RESULTS_DIR / "B_zoo_corr_sex.csv", index_col=0), "f1_sex", k=5)}
    print(fam)
    save_choice("ensemble_families", fam)
    run_cv("E24-meta", "B", f"Soft voting, metadata only: ADHD {fam['adhd']}; Sex {fam['sex']} (2x, nested)",
           voting_spec("adhd", fam["adhd"]), voting_spec("sex", fam["sex"]), focus="both",
           sample_weight="2x", threshold="nested", overwrite=True, verbose=False).summary()
    run_cv("E25-meta", "B", f"Stacking (cv=5, LR meta-learner), metadata only: ADHD {fam['adhd']}; Sex {fam['sex']} (2x, nested)",
           stacking_spec("adhd", fam["adhd"]), stacking_spec("sex", fam["sex"]), focus="both",
           sample_weight="2x", threshold="nested", overwrite=True, verbose=False).summary()
    show(["E22-lr_l2", "E22-et", "E22-lr_en", "E24-meta", "E25-meta"])
