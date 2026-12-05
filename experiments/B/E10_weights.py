"""E10: sample weights (2x female-ADHD), class weights, and both. ADHD focus, LightGBM on metadata, fixed 0.5."""
from experiments.B.common import pick_best, save_choice, show
from src.cv import run_cv
from src.models_adhd import meta_model_spec
from src.reference import reference_meta_spec

if __name__ == "__main__":
    ref_a, ref_s = reference_meta_spec("adhd"), reference_meta_spec("sex")
    cw_a = meta_model_spec("adhd", "lgbm", class_weight="balanced")
    run_cv("E10-weights", "B", "E04 specs + 2x female-ADHD sample weights (fixed 0.5)", ref_a, ref_s,
           focus="adhd", sample_weight="2x", threshold="fixed", overwrite=True)
    run_cv("E10-classw", "B", "ADHD LightGBM class_weight=balanced, no sample weights (fixed 0.5)", cw_a, ref_s,
           focus="adhd", sample_weight="none", threshold="fixed", overwrite=True)
    run_cv("E10-both", "B", "ADHD LightGBM class_weight=balanced + 2x sample weights (fixed 0.5)", cw_a, ref_s,
           focus="adhd", sample_weight="2x", threshold="fixed", overwrite=True)
    ids = ["E04", "E10-weights", "E10-classw", "E10-both"]
    show(ids)
    choice = pick_best(ids, "E04")
    print(choice)
    save_choice("weighting", choice)
