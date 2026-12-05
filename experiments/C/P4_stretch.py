"""P4 stretch rows: E50 multiple kernel learning, E51 Riemannian MDM, E52 self-training (gated),
E53 edge bagging, E54 Gaussian process classifier."""
import os

from experiments.C.common import run_sex
from src.models_sex import conn_spec, mdm_spec, mkl_spec

GRID = (0.05, 0.1, 0.2, 0.4, 0.6)

if __name__ == "__main__":
    run_sex("E50-mkl", f"Sex: SVC on w*RBF(metadata) + (1-w)*RBF(tangent a=0.2), w from {list(GRID)} by inner "
            "3-fold AUC on the training rows, Platt probabilities", mkl_spec("sex", weights=GRID))
    run_sex("E51-mdm", "Both targets: Riemannian MDM on shrunk matrices (a=0.2), connectome only; reduction: "
            "log-Euclidean class means with Riemannian distance (Riemannian class means ~90 s per fit)",
            mdm_spec("sex"), spec_adhd=mdm_spec("adhd"), focus="both")
    if os.environ.get("ALLOW_SEMI_SUPERVISED") == "1":
        raise SystemExit("E52 is approved but not implemented in this run")
    print("E52 skipped: awaiting approval (ALLOW_SEMI_SUPERVISED is not 1)", flush=True)
    run_sex("E53-bag", "Sex: BaggingClassifier(LR C=1, 50 estimators, max_features=0.1) on Fisher-z edges only "
            "(no metadata)", conn_spec("sex", "fisherz", "bag", with_meta=False))
    run_sex("E54-gp", "Sex: GaussianProcessClassifier (RBF, kernel fitted) on metadata + PCA-100 of Fisher-z "
            "edges; sample_weight='none' because GPC.fit takes no sample weights",
            conn_spec("sex", "pca", "gp", n_components=100),
            conv={"sample_weight": "none", "threshold": "nested"})
