"""C-best-sex-recmeta: best_sex_spec() with its metadata branch rebuilt from A's recommended preprocessing
(preprocessing.recommended_meta_spec, 'lr' family: median / one-hot / standard, site columns dropped).

Same connectome branch and model as E14-best-lr-C0.01 (tangent a=0.2 -> StandardScaler -> LR C=0.01),
paired with reference_meta_spec('adhd') like that row. Kept only if it beats E14-best-lr-C0.01 by more
than one fold SD. Run: python -m experiments.C.recmeta_refresh
"""
from experiments.C.common import mean_sd, run_sex
from src.models_sex import BEST_SEX_EXP_ID, conn_spec

if __name__ == "__main__":
    run_sex("C-best-sex-recmeta", "best_sex_spec with A's recommended metadata preprocessing "
            "(lr: median, one-hot, standard, site columns dropped) + tangent a=0.2 -> LR C=0.01",
            conn_spec("sex", "tangent", "lr", with_meta=True, meta="recommended", shrinkage=0.2, C=0.01))
    m, sd = mean_sd(BEST_SEX_EXP_ID)
    r, rsd = mean_sd("C-best-sex-recmeta")
    print(f"{BEST_SEX_EXP_ID} {m:.3f} +- {sd:.3f} | C-best-sex-recmeta {r:.3f} +- {rsd:.3f} | "
          f"beats by more than one SD: {r - m > sd}")
