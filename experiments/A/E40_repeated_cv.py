"""E40: repeated stratified 5-fold CV (5 repeats, joint-label stratification), NOT Table 1 rows.

Specs: the E03 spec, E18-lr-drop (the best meta spec when A7 ran) and the best meta spec now, all under the
P1 settings (2x weights, nested thresholds). Output: results/A_repeated_cv_phase1.csv with one row per
(spec, repeat, fold) ('fold'), per (spec, repeat) ('repeat') and per spec ('overall': mean over the 25
folds, SD over the 25 folds and SD of the 5 repeat means).
"""
import pandas as pd

from experiments.A.common import best_row, best_specs
from src import results
from src.analysis import repeated_cv
from src.config import RESULTS_DIR
from src.preprocessing import meta_spec

M = ["f1_adhd", "f1_sex", "score"]

if __name__ == "__main__":
    best = best_row()
    named = [("E03 spec", "E03", (meta_spec("adhd", "lr"), meta_spec("sex", "lr"))),
             ("E18-lr-drop spec", "E18-lr-drop", best_specs(results.load_rows(["E18-lr-drop"])[0])),
             (f"best meta spec now ({best['exp_id']})", best["exp_id"], best_specs(best))]
    out = []
    for label, ref, specs in named:
        print(label, flush=True)
        df = repeated_cv(*specs, n_repeats=5, verbose=True)
        for _, r in df.iterrows():
            out.append({"model": label, "reference_row": ref, "level": "fold", "repeat": int(r["repeat"]),
                        "fold": int(r["fold"]), **{m: r[m] for m in M}})
        rep = df.groupby("repeat")[M].mean()
        for k, r in rep.iterrows():
            out.append({"model": label, "reference_row": ref, "level": "repeat", "repeat": int(k), **r.to_dict()})
        out.append({"model": label, "reference_row": ref, "level": "overall",
                    **{m: df[m].mean() for m in M},
                    **{f"{m}_sd_over_25_folds": df[m].std(ddof=1) for m in M},
                    **{f"{m}_sd_over_5_repeat_means": rep[m].std(ddof=1) for m in M}})
        o = out[-1]
        print(f"  mean score {o['score']:.4f}; SD over 25 folds {o['score_sd_over_25_folds']:.4f}; "
              f"SD of repeat means {o['score_sd_over_5_repeat_means']:.4f}", flush=True)
    pd.DataFrame(out).to_csv(RESULTS_DIR / "A_repeated_cv_phase1.csv", index=False)
