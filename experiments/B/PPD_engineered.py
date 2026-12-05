"""PP-D engineered metadata features (P2 item 8): ratio/interaction features and age bins + age-normalised SDQ."""
from experiments.B.common import load_choices, pick_best, save_choice, show
from src.cv import run_cv
from src.features_meta import RATIO_FEATURES
from src.models_adhd import meta_model_spec
from src.reference import reference_meta_spec

if __name__ == "__main__":
    ref_s = reference_meta_spec("sex")
    run_cv("PPD-ratios", "B", f"E11-nested + {len(RATIO_FEATURES)} documented ratio/interaction features",
           meta_model_spec("adhd", "lgbm", features="ratios"), ref_s, focus="adhd",
           sample_weight="2x", threshold="nested", overwrite=True)
    run_cv("PPD-agenorm", "B", "E11-nested + age bins and SDQ z-scores within age bin (AgeNormalizer, training fold)",
           meta_model_spec("adhd", "lgbm", features="agebin+agenorm"), ref_s, focus="adhd",
           sample_weight="2x", threshold="nested", overwrite=True)
    show(["E11-nested", "PPD-sdq", "PPD-ratios", "PPD-agenorm"])
    save_choice("ratios", pick_best(["PPD-ratios"], "E11-nested"))
    save_choice("agenorm", pick_best(["PPD-agenorm"], "E11-nested"))
    print(load_choices()["ratios"], load_choices()["agenorm"])
