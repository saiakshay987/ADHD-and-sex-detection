"""E29: probability calibration of the best LightGBM and best logistic-regression metadata specs.

'Best so far' = the highest mean project score among the P1 rows (E17-, E18-, PPC-) of each family.
The final model step is wrapped in CalibratedClassifierCV(method, cv=3) by calibration.calibrated.
"""
from experiments.A.common import SETTINGS, best_row, meta_row, parse_meta_name
from src.calibration import calibrated
from src.preprocessing import meta_spec

if __name__ == "__main__":
    for model, name in (("lgbm", "LightGBM"), ("lr", "Logistic regression")):
        base = best_row(prefixes=("E17-", "E18-", "PPC-"), model=model)
        k = parse_meta_name(base["specs"]["adhd"]["name"])
        print(f"best {model} P1 spec: {base['exp_id']} (score {base['mean']['score']:.3f})", flush=True)
        for method in ("none", "isotonic", "sigmoid"):
            meta_row(f"E29-{model}-{method}",
                     f"{name}, metadata as {base['exp_id']}, calibration {method} (cv=3); {SETTINGS}",
                     model=model, impute=k["impute"], encode=k["encode"], scale=k["scale"],
                     drop_site=k["drop_site"], wrap=lambda s, m=method: calibrated(s, m))
