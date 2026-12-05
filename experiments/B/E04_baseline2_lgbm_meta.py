"""E04 Baseline 2: LightGBM defaults on the metadata, both targets, fixed 0.5, no weights. Plus A1 confusion plots."""
from src import features, results
from src.cv import run_cv
from src.config import FIG_DIR
from src.reference import reference_meta_spec
from src.report_adhd import plot_confusion

EXP_ID = "E04"

if __name__ == "__main__":
    res = run_cv(EXP_ID, "B", "Baseline 2: LightGBM, metadata (both targets)",
                 reference_meta_spec("adhd"), reference_meta_spec("sex"), focus="both",
                 sample_weight="none", threshold="fixed")
    res.summary()
    oof = results.load_oof(EXP_ID)
    y_a, y_s = features.get_labels(oof.index)
    out = FIG_DIR / "B"
    plot_confusion(y_a, oof["pred_adhd"], "E04 ADHD (out-of-fold, 5 folds)", out / "confusion_E04_adhd.png",
                   class_names=("Control", "ADHD"))
    plot_confusion(y_s, oof["pred_sex"], "E04 Sex (out-of-fold, 5 folds)", out / "confusion_E04_sex.png",
                   class_names=("Male", "Female"))
