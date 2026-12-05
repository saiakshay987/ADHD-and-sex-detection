"""E22 model zoo: 12 families on the metadata, same family for both targets (focus='both'),
base features, 2x sample weights, nested thresholds. Saves OOF-probability correlations between families."""
import pandas as pd

from experiments.B.common import row, save_choice
from src import results
from src.config import RESULTS_DIR
from src.cv import run_cv
from src.models_adhd import MODELS, meta_model_spec

if __name__ == "__main__":
    for m in MODELS:
        run_cv(f"E22-{m}", "B", f"Model zoo: {m} on metadata, both targets (2x weights, nested threshold)",
               meta_model_spec("adhd", m), meta_model_spec("sex", m), focus="both",
               sample_weight="2x", threshold="nested", overwrite=True, verbose=False)
        r = row(f"E22-{m}")
        print(f"E22-{m:9s} ADHD F1 {r['mean']['f1_adhd']:.3f}±{r['sd']['f1_adhd']:.3f}  "
              f"Sex F1 {r['mean']['f1_sex']:.3f}±{r['sd']['f1_sex']:.3f}  score {r['mean']['score']:.3f}", flush=True)
    for tgt, col in (("adhd", "p_adhd"), ("sex", "p_sex")):
        P = pd.DataFrame({m: results.load_oof(f"E22-{m}")[col] for m in MODELS})
        P.corr().round(4).to_csv(RESULTS_DIR / ("B_zoo_corr.csv" if tgt == "adhd" else "B_zoo_corr_sex.csv"))
    summ = pd.DataFrame({m: {"f1_adhd": row(f"E22-{m}")["mean"]["f1_adhd"], "sd_adhd": row(f"E22-{m}")["sd"]["f1_adhd"],
                             "f1_sex": row(f"E22-{m}")["mean"]["f1_sex"], "sd_sex": row(f"E22-{m}")["sd"]["f1_sex"]}
                         for m in MODELS}).T
    summ.to_csv(RESULTS_DIR / "B_zoo_summary.csv")
    print(summ.sort_values("f1_adhd", ascending=False).round(3))
    print(pd.read_csv(RESULTS_DIR / "B_zoo_corr.csv", index_col=0).round(2).to_string())
