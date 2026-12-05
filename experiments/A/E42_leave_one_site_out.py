"""E42: leave-one-site-out CV on the best meta spec (study site only forms the folds) -> results/A_loso_phase1.csv.

Run on the best meta spec as it is, and on the same preprocessing with the site/year/scan columns switched
(kept <-> dropped), because a held-out site is exactly the case where those columns cannot help. Study
site 2 has about 10 train-dev children, so its F1 values are very noisy (n_valid is in the table).
"""
import pandas as pd

from experiments.A.common import best_row, parse_meta_name
from src.analysis import leave_one_site_out
from src.calibration import calibrated
from src.config import RESULTS_DIR
from src.preprocessing import meta_spec

if __name__ == "__main__":
    best = best_row()
    k = parse_meta_name(best["specs"]["adhd"]["name"])
    print("best meta spec:", best["exp_id"], flush=True)
    out = []
    for drop in (k["drop_site"], not k["drop_site"]):
        specs = [calibrated(meta_spec(t, k["model"], k["impute"], k["encode"], k["scale"], drop), k["calibration"])
                 for t in ("adhd", "sex")]
        df = leave_one_site_out(*specs)
        df.insert(0, "site_columns", "dropped" if drop else "kept")
        df.insert(0, "reference_row", best["exp_id"] if drop == k["drop_site"] else f"{best['exp_id']} with site switched")
        out.append(df)
        w = (df["score"] * df["n_valid"]).sum() / df["n_valid"].sum()
        print(f"site columns {'dropped' if drop else 'kept'}: mean score over sites {df['score'].mean():.3f}, "
              f"size-weighted {w:.3f}")
        print(df[["site", "n_valid", "n_adhd", "n_female", "f1_adhd", "f1_sex", "score"]].round(3).to_string(index=False))
    pd.concat(out, ignore_index=True).to_csv(RESULTS_DIR / "A_loso_phase1.csv", index=False)
