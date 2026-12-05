"""A8: Nadeau-Bengio corrected paired t-tests on per-fold project scores -> results/A_paired_tests_phase1.csv.

Two comparison types, marked in the column ``comparison``:
  vs_E03                            every A row against E03 (E03 uses fixed 0.5 thresholds and no weights,
                                    so P1+ rows differ from it in settings as well as in preprocessing);
  vs_family_default_same_settings   every variant against the default of its model family under the SAME
                                    sample-weight / threshold settings (lgbm: native NaN, native
                                    categoricals; lr: median, one-hot, standard scaler).
Family defaults per settings: (lgbm, 2x, nested) = E17-lgbm-native; (lr, 2x, nested) = E17-lr-median;
(lr, none, fixed) = E03. Rows whose settings have no family default (for example E31-fixed) are skipped
for that comparison type. p_holm is Holm-adjusted within each comparison type.
"""
import pandas as pd

from experiments.A.common import parse_meta_name
from src import results
from src.analysis import corrected_paired_ttest
from src.config import RESULTS_DIR

DEFAULTS = {("lgbm", "2x", "nested"): "E17-lgbm-native", ("lr", "2x", "nested"): "E17-lr-median",
            ("lr", "none", "fixed"): "E03"}


def holm(p):
    p = pd.Series(p, dtype=float)
    order = p.sort_values().index
    adj, run = pd.Series(index=p.index, dtype=float), 0.0
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[idx]))
        adj[idx] = run
    return adj


if __name__ == "__main__":
    a_rows = [r for r in results.load_rows() if r["owner"] == "A"]
    out = []
    for r in a_rows:
        name = r["specs"]["adhd"]["name"]
        fam = parse_meta_name(name)["model"] if name.startswith("meta-") else None
        st = (r["settings"]["sample_weight"], r["settings"]["threshold"])
        pairs = [("vs_E03", "E03")]
        if fam and (fam, *st) in DEFAULTS:
            pairs.append(("vs_family_default_same_settings", DEFAULTS[(fam, *st)]))
        for kind, ref in pairs:
            if ref == r["exp_id"]:
                continue
            t = corrected_paired_ttest(r["exp_id"], ref)
            out.append({"comparison": kind, "exp_a": r["exp_id"], "exp_b": ref, "family": fam or "dummy",
                        "settings_a": "/".join(st), **{k: v for k, v in t.items()
                                                       if k not in ("exp_a", "exp_b", "metric")}})
    df = pd.DataFrame(out)
    df["p_holm"] = pd.concat([holm(g["p_value"]) for _, g in df.groupby("comparison")]).sort_index()
    df.to_csv(RESULTS_DIR / "A_paired_tests_phase1.csv", index=False)
    pd.set_option("display.width", 200)
    print(df[["comparison", "exp_a", "exp_b", "mean_a", "mean_b", "mean_diff", "p_value", "p_holm"]]
          .round(4).to_string(index=False))
