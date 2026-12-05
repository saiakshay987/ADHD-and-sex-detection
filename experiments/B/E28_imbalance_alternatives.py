"""E28 imbalance alternatives, all inside the fold: random under-sampling, EasyEnsemble, BalancedRandomForest.
Resampling pipelines cannot take row weights, so these rows use sample_weight='none' (nested thresholds still tune
the weighted F1); E28-ref is the matching no-resampling LightGBM row. ADHD focus, reference sex model."""
from experiments.B.common import pick_best, save_choice, show
from src.cv import run_cv
from src.imbalance import make_balanced_rf, make_easy_ensemble
from src.models_adhd import custom_meta_spec, meta_model_spec
from src.reference import reference_meta_spec
from lightgbm import LGBMClassifier
from imblearn.under_sampling import RandomUnderSampler
from src.config import N_JOBS, SEED

if __name__ == "__main__":
    ref_s = reference_meta_spec("sex")
    kw = dict(focus="adhd", sample_weight="none", threshold="nested", overwrite=True, verbose=False)
    run_cv("E28-ref", "B", "LightGBM metadata, no weights, nested threshold (reference for E28)",
           meta_model_spec("adhd", "lgbm"), ref_s, **kw).summary()
    under = custom_meta_spec("adhd-lgbm-under", lambda: LGBMClassifier(random_state=SEED, n_jobs=N_JOBS, deterministic=True,
                                                                      force_row_wise=True, verbose=-1),
                             kind="tree", make_sampler=lambda: RandomUnderSampler(random_state=SEED),
                             notes="RandomUnderSampler -> LightGBM")
    run_cv("E28-under", "B", "RandomUnderSampler + LightGBM (inside fold, no weights, nested threshold)", under, ref_s, **kw).summary()
    easy = custom_meta_spec("adhd-easyens", lambda: make_easy_ensemble(n_estimators=20), kind="linear",
                            notes="EasyEnsembleClassifier(20 AdaBoost on balanced under-samples)")
    run_cv("E28-easyens", "B", "EasyEnsembleClassifier, 20 estimators (inside fold, no weights, nested threshold)", easy, ref_s, **kw).summary()
    brf = custom_meta_spec("adhd-brf", lambda: make_balanced_rf(n_estimators=300), kind="linear",
                           notes="BalancedRandomForestClassifier(300 trees)")
    run_cv("E28-brf", "B", "BalancedRandomForest, 300 trees (inside fold, no weights, nested threshold)", brf, ref_s, **kw).summary()
    ids = ["E28-ref", "E28-under", "E28-easyens", "E28-brf"]
    show(ids)
    save_choice("imbalance_alternatives", pick_best(ids, "E28-ref"))
