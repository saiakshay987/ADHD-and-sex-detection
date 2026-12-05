"""E11 nested threshold tuning, PP-D SDQ cleanup and the A4 subgroup table (Phase 1, P1 items 5-7)."""
import pandas as pd

from experiments.B.common import load_choices, pick_best, row, save_choice, show
from src.config import RESULTS_DIR
from src.cv import run_cv
from src.models_adhd import meta_model_spec
from src.reference import reference_meta_spec
from src.report_adhd import subgroup_table

if __name__ == "__main__":
    best = load_choices()["weighting"]["best"]                 # E10-weights, E10-classw or E10-both
    cw = "balanced" if best in ("E10-classw", "E10-both") else None
    sw = "2x" if best in ("E10-weights", "E10-both") else "none"
    ref_s = reference_meta_spec("sex")
    adhd = meta_model_spec("adhd", "lgbm", class_weight=cw)
    run_cv("E11-nested", "B", f"{best} setup + nested threshold tuning (inner 4-fold, weighted F1)", adhd, ref_s,
           focus="adhd", sample_weight=sw, threshold="nested", overwrite=True)
    thr = pd.DataFrame([{"fold": f["fold"], "t_adhd": f["t_adhd"], "t_sex": f["t_sex"]} for f in row("E11-nested")["folds"]])
    thr.to_csv(RESULTS_DIR / "B_E11_thresholds.csv", index=False)
    print(thr.to_string(index=False))
    run_cv("PPD-sdq", "B", "E11-nested + SDQ cleanup (derived externalizing/internalizing dropped)",
           meta_model_spec("adhd", "lgbm", features="sdq", class_weight=cw), ref_s,
           focus="adhd", sample_weight=sw, threshold="nested", overwrite=True)
    ids = ["E04", "E10-weights", "E10-classw", "E10-both", "E11-nested", "PPD-sdq"]
    show(ids)
    save_choice("threshold", pick_best(["E11-nested"], best))
    save_choice("sdq", pick_best(["PPD-sdq"], "E11-nested"))
    tabs = pd.concat([subgroup_table(e) for e in ids if e != "E10-both" or True])
    tabs.to_csv(RESULTS_DIR / "B_subgroups_phase1.csv", index=False)
    print(tabs[tabs.exp_id.isin(["E04", "E11-nested", "PPD-sdq"])].round(3).to_string(index=False))
