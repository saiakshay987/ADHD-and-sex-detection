"""Shared helper for Person A's metadata-preprocessing rows (focus='both', same variant for both targets)."""
from __future__ import annotations

import warnings

from src import results
from src.cv import run_cv
from src.preprocessing import meta_spec

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def meta_row(exp_id: str, description: str, *, model: str, impute=None, encode=None, scale=None,
             drop_site: bool = False, sample_weight: str = "2x", threshold: str = "nested",
             wrap=None, overwrite: bool = False):
    """Run one Table 1 row with the same meta_spec variant for ADHD and Sex_F (owner 'A').

    wrap : optional function ModelSpec -> ModelSpec (for example calibration.calibrated).
    P1+ conventions: sample_weight='2x', threshold='nested'.
    """
    if not overwrite and results.row_path(exp_id).exists():
        print(f"[{exp_id}] row exists, skipping", flush=True)
        return None
    specs = [meta_spec(t, model, impute, encode, scale, drop_site) for t in ("adhd", "sex")]
    if wrap is not None:
        specs = [wrap(s) for s in specs]
    res = run_cv(exp_id, "A", description, specs[0], specs[1], focus="both",
                 sample_weight=sample_weight, threshold=threshold, overwrite=overwrite)
    res.summary()
    return res


SETTINGS = "2x weights, nested thresholds, both targets"


# --------------------------------------------------------------------------------------
# choosing and rebuilding the best saved meta spec
# --------------------------------------------------------------------------------------
def parse_meta_name(name: str) -> dict:
    """Inverse of the meta_spec name: 'meta-<model>-<impute>-<encode>-<scale>[-nosite]-<target>[-cal-<m>]'."""
    parts = name.split("-")
    if parts[0] != "meta":
        raise ValueError(f"not a meta_spec name: {name}")
    cal = parts[parts.index("cal") + 1] if "cal" in parts else "none"
    return {"model": parts[1], "impute": parts[2], "encode": parts[3], "scale": parts[4],
            "drop_site": "nosite" in parts, "calibration": cal}


def spec_from_name(name: str, target: str):
    """Rebuild a (possibly calibrated) meta spec from a saved row's spec name."""
    from src.calibration import calibrated
    k = parse_meta_name(name)
    spec = meta_spec(target, k["model"], k["impute"], k["encode"], k["scale"], k["drop_site"])
    return calibrated(spec, k["calibration"])


def candidate_rows(prefixes=None, model=None, exclude=()):
    """Saved A rows built with meta_spec under the P1 conventions (2x weights, nested thresholds)."""
    out = []
    for r in results.load_rows():
        n = r["specs"].get("adhd", {}).get("name", "")
        if (r["owner"] != "A" or not n.startswith("meta-") or r["exp_id"] in exclude
                or r["settings"].get("sample_weight") != "2x" or r["settings"].get("threshold") != "nested"):
            continue
        if prefixes and not r["exp_id"].startswith(tuple(prefixes)):
            continue
        if model and parse_meta_name(n)["model"] != model:
            continue
        out.append(r)
    return out


def best_row(prefixes=None, model=None, exclude=()):
    """The candidate row with the highest mean project score (ties: first in natural id order)."""
    rows = candidate_rows(prefixes, model, exclude)
    if not rows:
        raise LookupError("no candidate rows")
    return max(rows, key=lambda r: r["mean"]["score"])


def best_specs(row):
    """(spec_adhd, spec_sex) of a saved row."""
    return spec_from_name(row["specs"]["adhd"]["name"], "adhd"), spec_from_name(row["specs"]["sex"]["name"], "sex")
