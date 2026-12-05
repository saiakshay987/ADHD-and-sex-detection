"""PP-D handedness category (PPD-hand) and PP-H SMOTE / ADASYN on the metadata only (inside the fold)."""
from imblearn.over_sampling import ADASYN, SMOTE

from experiments.B.common import pick_best, save_choice, show
from src.config import SEED
from src.cv import run_cv
from src.models_adhd import custom_meta_spec, meta_model_spec
from sklearn.linear_model import LogisticRegression
from src.reference import reference_meta_spec

if __name__ == "__main__":
    ref_s = reference_meta_spec("sex")
    run_cv("PPD-hand", "B", "E11-nested + handedness category (left/mixed/right from the EHQ index)",
           meta_model_spec("adhd", "lgbm", features="hand"), ref_s, focus="adhd",
           sample_weight="2x", threshold="nested", overwrite=True, verbose=False).summary()
    save_choice("hand", pick_best(["PPD-hand"], "E11-nested"))
    lr = lambda: LogisticRegression(max_iter=2000, random_state=SEED)   # noqa: E731
    kw = dict(focus="adhd", sample_weight="none", threshold="nested", overwrite=True, verbose=False)
    run_cv("PPH-ref", "B", "Logistic regression (L2) on metadata, no weights, nested threshold (reference for PPH)",
           custom_meta_spec("adhd-lr", lr, kind="linear"), ref_s, **kw).summary()
    run_cv("PPH-smote", "B", "SMOTE (k=5, inside fold) + logistic regression on metadata, nested threshold",
           custom_meta_spec("adhd-lr-smote", lr, kind="linear", make_sampler=lambda: SMOTE(k_neighbors=5, random_state=SEED)),
           ref_s, **kw).summary()
    run_cv("PPH-adasyn", "B", "ADASYN (k=5, inside fold) + logistic regression on metadata, nested threshold",
           custom_meta_spec("adhd-lr-adasyn", lr, kind="linear", make_sampler=lambda: ADASYN(n_neighbors=5, random_state=SEED)),
           ref_s, **kw).summary()
    show(["E11-nested", "PPD-hand", "PPH-ref", "PPH-smote", "PPH-adasyn"])
    save_choice("smote", pick_best(["PPH-smote", "PPH-adasyn"], "PPH-ref"))
