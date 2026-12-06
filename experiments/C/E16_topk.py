"""E16: univariate top-k Fisher-z edges (SelectKBest fitted per fold)."""
from experiments.C.common import run_sex
from src.models_sex import conn_spec

if __name__ == "__main__":
    for k in (100, 300, 1000):
        run_sex(f"E16-f-k{k}-lr", f"Sex: metadata + top-{k} Fisher-z edges (ANOVA F) -> logistic regression",
                conn_spec("sex", "topk", "lr", k=k, score="f_classif"))
    run_sex("E16-mi-k300-lr", "Sex: metadata + top-300 Fisher-z edges by mutual information -> logistic "
            "regression; reduction: MI computed on the top-3000 ANOVA-F edges of the training fold "
            "(MI on all 19,900 edges ~150 s per fit, >1 h per row)",
            conn_spec("sex", "topk", "lr", k=300, score="mutual_info", prefilter_k=3000))
    run_sex("E16-f-k300-lgbm", "Sex: metadata + top-300 Fisher-z edges (ANOVA F) -> LightGBM defaults",
            conn_spec("sex", "topk", "lgbm", k=300, score="f_classif"))
