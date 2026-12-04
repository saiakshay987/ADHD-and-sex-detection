"""[A] Load, merge and clean the raw WiDS 2025 files (techniques A1-A5).

Technique map
-------------
A1  load_raw / merge_tables ......... STATELESS  merge on participant_id, one-to-one, row-count asserts
A2  clean_impossible ................ STATELESS  impossible / out-of-range values -> NaN (rules in IMPOSSIBLE_RULES)
A3  find_drop_columns, DROP_COLUMNS . STATELESS  ID-like and constant columns (list decided on train-dev only)
A4  ks_drift, chi2_drift,
    adversarial_validation .......... analysis utilities (train vs test inputs, never labels)
A5  ColumnDropper, SITE_COLUMNS ..... FITTED-safe transformer: one switch to keep or drop site/year columns

The connectome edges are always kept in a separate DataFrame with the same index as the metadata.
"""
from __future__ import annotations

import time
from typing import NamedTuple, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import (DATA_DIR, ID_COL, PROCESSED_DIR, RAW_FILES, SEED, TARGET_ADHD,
                        TARGET_SEX, TARGETS)

# --------------------------------------------------------------------------------------
# Column groups (names from the Data Dictionary)
# --------------------------------------------------------------------------------------
SITE_COL = "Basic_Demos_Study_Site"
SCAN_LOC_COL = "MRI_Track_Scan_Location"
YEAR_COL = "Basic_Demos_Enroll_Year"
AGE_COL = "MRI_Track_Age_at_Scan"
EHQ_COL = "EHQ_EHQ_Total"

#: Columns that encode where/when a child was recruited or scanned. The test set comes from a
#: different site/period, so these are the first candidates to drop (see ColumnDropper).
SITE_COLUMNS = [YEAR_COL, SITE_COL, SCAN_LOC_COL]

#: Unordered categorical codes.
NOMINAL_COLS = [SITE_COL, "PreInt_Demos_Fam_Child_Ethnicity", "PreInt_Demos_Fam_Child_Race",
                SCAN_LOC_COL]
#: Ordered categorical codes (Barratt education / occupation; order from the Data Dictionary).
ORDINAL_COLS = ["Barratt_Barratt_P1_Edu", "Barratt_Barratt_P1_Occ",
                "Barratt_Barratt_P2_Edu", "Barratt_Barratt_P2_Occ"]
CATEGORICAL_COLS = [YEAR_COL] + NOMINAL_COLS + ORDINAL_COLS  # column order of the categorical file

APQ_COLS = ["APQ_P_APQ_P_CP", "APQ_P_APQ_P_ID", "APQ_P_APQ_P_INV", "APQ_P_APQ_P_OPD",
            "APQ_P_APQ_P_PM", "APQ_P_APQ_P_PP"]
SDQ_SUBSCALES = ["SDQ_SDQ_Conduct_Problems", "SDQ_SDQ_Emotional_Problems",
                 "SDQ_SDQ_Hyperactivity", "SDQ_SDQ_Peer_Problems", "SDQ_SDQ_Prosocial"]
SDQ_COMPOSITES = ["SDQ_SDQ_Difficulties_Total", "SDQ_SDQ_Externalizing", "SDQ_SDQ_Internalizing"]
SDQ_IMPACT = "SDQ_SDQ_Generating_Impact"
SDQ_COLS = SDQ_SUBSCALES + SDQ_COMPOSITES + [SDQ_IMPACT]
QUANTITATIVE_COLS = [EHQ_COL, "ColorVision_CV_Score"] + APQ_COLS + SDQ_COLS + [AGE_COL]
#: Columns treated as numeric by default pipelines (enrol year is an ordered number).
NUMERIC_COLS = [YEAR_COL] + QUANTITATIVE_COLS

# Documented category codes (Data Dictionary). Anything else is impossible -> NaN.
EDU_LEVELS = [3, 6, 9, 12, 15, 18, 21]
OCC_LEVELS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
VALID_CODES = {
    SITE_COL: [1, 2, 3, 4, 5],
    "PreInt_Demos_Fam_Child_Ethnicity": [0, 1, 2, 3],
    "PreInt_Demos_Fam_Child_Race": list(range(12)),
    SCAN_LOC_COL: [1, 2, 3, 4],
    "Barratt_Barratt_P1_Edu": EDU_LEVELS,
    "Barratt_Barratt_P2_Edu": EDU_LEVELS,
    "Barratt_Barratt_P1_Occ": OCC_LEVELS,
    "Barratt_Barratt_P2_Occ": OCC_LEVELS,
}

# --------------------------------------------------------------------------------------
# A2: impossible-value rules. (column, low, high, reason). Values outside [low, high] -> NaN.
# --------------------------------------------------------------------------------------
#: EHQ laterality values within this tolerance outside [-100, 100] are rounding artefacts
#: (the test file has +/-100.05) and are clipped back to +/-100 instead of being set to NaN.
EHQ_ROUNDING_TOL = 0.5

IMPOSSIBLE_RULES = [
    # Age at scan: the study recruits children and adolescents (5-21 years). An age of 0 is a
    # placeholder, not a real age. Upper bound leaves a margin over the 21-year limit.
    (AGE_COL, 5.0, 22.0, "age at scan outside the 5-21 recruitment range (e.g. 0 = placeholder)"),
    # EHQ laterality index is defined on [-100, 100] (Data Dictionary).
    (EHQ_COL, -100.0, 100.0, "EHQ laterality index outside [-100, 100]"),
    # Ishihara colour-vision score: number of plates read correctly, 0..14 in this data.
    ("ColorVision_CV_Score", 0.0, 14.0, "colour-vision score outside 0..14"),
    # SDQ scoring: each of the five subscales is 0..10; impact 0..10;
    # externalizing / internalizing 0..20; total difficulties 0..40.
    *[(c, 0.0, 10.0, "SDQ subscale outside 0..10") for c in SDQ_SUBSCALES],
    (SDQ_IMPACT, 0.0, 10.0, "SDQ impact outside 0..10"),
    ("SDQ_SDQ_Externalizing", 0.0, 20.0, "SDQ externalizing outside 0..20"),
    ("SDQ_SDQ_Internalizing", 0.0, 20.0, "SDQ internalizing outside 0..20"),
    ("SDQ_SDQ_Difficulties_Total", 0.0, 40.0, "SDQ total difficulties outside 0..40"),
    # APQ: the dictionary gives no ranges; only negative scores are impossible.
    *[(c, 0.0, np.inf, "negative APQ score") for c in APQ_COLS],
]

#: A3 result: ID-like and constant columns found on train-dev (see find_drop_columns and the
#: EDA). participant_id is used as the index, so it never appears as a feature column. No
#: metadata column was constant or ID-like on train-dev, so the list is empty.
DROP_COLUMNS: list[str] = []


class RawData(NamedTuple):
    """Output of load_raw: metadata (+ labels for train), edges (same index) and a report."""
    meta: pd.DataFrame
    edges: pd.DataFrame
    report: dict


# --------------------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------------------
def _files(split: str, version: str) -> dict:
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    if version not in ("new", "old"):
        raise ValueError("version must be 'new' or 'old'")
    key = (split, "new") if split == "test" else (split, version)  # one test version only
    return {k: DATA_DIR / v for k, v in RAW_FILES[key].items()}


def _read_table(path) -> pd.DataFrame:
    df = pd.read_excel(path) if str(path).endswith(".xlsx") else pd.read_csv(path, engine="pyarrow")
    if ID_COL not in df.columns:
        raise KeyError(f"{path.name} has no {ID_COL} column")
    df[ID_COL] = df[ID_COL].astype(str).str.strip()
    dups = df[ID_COL].duplicated()
    assert not dups.any(), f"{path.name}: {dups.sum()} duplicated participant_id values"
    return df


def read_edges(split: str = "train", version: str = "new", dtype=np.float64) -> pd.DataFrame:
    """Read the connectome CSV as a DataFrame indexed by participant_id (columns = edge names)."""
    df = _read_table(_files(split, version)["connectome"])
    return df.set_index(ID_COL).astype(dtype)


def merge_tables(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """A1 (STATELESS). Merge tables on participant_id with validate='one_to_one'.

    Reports the IDs missing from any table and asserts every table has the same row count and
    ID set, so a silent inner join can never drop children.
    """
    id_sets = {k: set(t[ID_COL]) for k, t in tables.items()}
    all_ids = set().union(*id_sets.values())
    missing = {k: sorted(all_ids - s) for k, s in id_sets.items()}
    report = {"n_rows": {k: len(t) for k, t in tables.items()},
              "missing_ids": {k: v for k, v in missing.items() if v}}
    if report["missing_ids"]:
        for k, v in report["missing_ids"].items():
            print(f"[merge] {len(v)} IDs missing from {k}: {v[:5]}{' ...' if len(v) > 5 else ''}")
    assert not report["missing_ids"], "ID sets differ across files; see report['missing_ids']"

    names = list(tables)
    merged = tables[names[0]]
    for k in names[1:]:
        merged = merged.merge(tables[k], on=ID_COL, how="inner", validate="one_to_one")
    assert len(merged) == len(tables[names[0]]), "row count changed during merge"
    return merged.set_index(ID_COL), report


def load_raw(split: str = "train", version: str = "new", edges: bool = True,
             use_cache: bool = False, verbose: bool = True) -> RawData:
    """A1 (STATELESS). Read and merge categorical + quantitative (+ labels) + connectome IDs.

    Parameters
    ----------
    split : 'train' or 'test'.
    version : 'new' (default) or 'old'. The test set has a single version.
    edges : read the connectome (slow: about a minute per CSV). If False, ``edges`` is empty.
    use_cache : read edges from data/processed/edges_raw_<split>.parquet (float32) when it exists
        (only for version='new').

    Returns
    -------
    RawData(meta, edges, report): meta holds metadata columns (+ ADHD_Outcome, Sex_F for train),
    indexed by participant_id; edges holds the 19,900 edge columns with the same index order.
    """
    t0 = time.time()
    f = _files(split, version)
    tables = {"categorical": _read_table(f["categorical"]),
              "quantitative": _read_table(f["quantitative"])}
    if "labels" in f:
        tables["labels"] = _read_table(f["labels"])[[ID_COL] + TARGETS]

    cache = PROCESSED_DIR / f"edges_raw_{split}.parquet"
    if edges and use_cache and version == "new" and cache.exists():
        e = pd.read_parquet(cache)
        e.index = e.index.astype(str)
    elif edges:
        e = read_edges(split, version)
    else:
        e = None
    if e is not None:
        tables["connectome"] = pd.DataFrame({ID_COL: e.index.to_numpy()})

    meta, report = merge_tables(tables)
    meta = meta[[c for c in CATEGORICAL_COLS + QUANTITATIVE_COLS + TARGETS if c in meta.columns]]
    if e is not None:
        e = e.loc[meta.index]
        assert e.index.equals(meta.index)
    else:
        e = pd.DataFrame(index=meta.index)
    report.update(split=split, version=version, n=len(meta), n_edges=e.shape[1],
                  seconds=round(time.time() - t0, 1))
    if verbose:
        print(f"[load_raw] {split}/{version}: {len(meta)} children, {meta.shape[1]} metadata cols, "
              f"{e.shape[1]} edges ({report['seconds']} s)")
    return RawData(meta, e, report)


def load_labels(version: str = "new") -> pd.DataFrame:
    """Training labels only (fast). Indexed by participant_id."""
    return _read_table(_files("train", version)["labels"]).set_index(ID_COL)[TARGETS]


def split_xy(meta: pd.DataFrame):
    """Split a merged train frame into (X, y_adhd, y_sex)."""
    return meta.drop(columns=TARGETS), meta[TARGET_ADHD], meta[TARGET_SEX]


# --------------------------------------------------------------------------------------
# A2: impossible values
# --------------------------------------------------------------------------------------
def clean_impossible(df: pd.DataFrame, verbose: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A2 (STATELESS). Set impossible values to NaN using IMPOSSIBLE_RULES and VALID_CODES.

    Per-child rules only (nothing learned across children), so it is safe to apply before the
    split. EHQ values within EHQ_ROUNDING_TOL of +/-100 are clipped to +/-100 first.

    Returns (cleaned copy, log DataFrame with one row per rule: column, rule, n_changed).
    """
    out = df.copy()
    log = []
    if EHQ_COL in out:
        ehq = out[EHQ_COL]
        near = ehq.abs().gt(100) & ehq.abs().le(100 + EHQ_ROUNDING_TOL)
        out.loc[near, EHQ_COL] = np.sign(ehq[near]) * 100.0
        log.append((EHQ_COL, f"clip |EHQ| in (100, {100 + EHQ_ROUNDING_TOL}] to 100", int(near.sum())))
    for col, lo, hi, why in IMPOSSIBLE_RULES:
        if col not in out:
            continue
        bad = out[col].notna() & ~out[col].between(lo, hi)
        out.loc[bad, col] = np.nan
        log.append((col, why, int(bad.sum())))
    for col, codes in VALID_CODES.items():
        if col not in out:
            continue
        bad = out[col].notna() & ~out[col].isin(codes)
        out.loc[bad, col] = np.nan
        log.append((col, "code not in the Data Dictionary", int(bad.sum())))
    log = pd.DataFrame(log, columns=["column", "rule", "n_changed"])
    if verbose:
        print(log[log.n_changed > 0].to_string(index=False))
    return out, log


# --------------------------------------------------------------------------------------
# A3: ID-like and constant columns
# --------------------------------------------------------------------------------------
def find_drop_columns(df: pd.DataFrame, id_unique_frac: float = 0.95) -> dict[str, list[str]]:
    """A3 (STATELESS analysis). Find constant and ID-like columns. Run on train-dev only.

    constant: at most one distinct non-missing value.
    id_like : object/string columns whose values are (nearly) all unique, or integer columns that
              are unique per row and strictly increasing with row order (row counters).
    """
    constant = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    id_like = []
    for c in df.columns:
        s = df[c].dropna()
        if len(s) == 0:
            continue
        frac = s.nunique() / len(s)
        if (s.dtype == object and frac >= id_unique_frac) or (
                pd.api.types.is_integer_dtype(s) and frac == 1.0 and s.is_monotonic_increasing):
            id_like.append(c)
    return {"constant": constant, "id_like": id_like}


def drop_columns(df: pd.DataFrame, columns: Sequence[str] = None) -> pd.DataFrame:
    """A3 (STATELESS). Drop DROP_COLUMNS (or the given list) when present."""
    columns = DROP_COLUMNS if columns is None else columns
    return df.drop(columns=[c for c in columns if c in df.columns])


def clean_meta(df: pd.DataFrame) -> pd.DataFrame:
    """A2 + A3 in one call (STATELESS)."""
    return drop_columns(clean_impossible(df)[0])


# --------------------------------------------------------------------------------------
# A4: train vs test drift (inputs only)
# --------------------------------------------------------------------------------------
def ks_drift(train: pd.DataFrame, test: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """A4. Two-sample Kolmogorov-Smirnov test per numeric column, ranked by statistic."""
    rows = []
    for c in columns:
        a, b = train[c].dropna(), test[c].dropna()
        if len(a) == 0 or len(b) == 0:
            continue
        r = stats.ks_2samp(a, b)
        rows.append((c, r.statistic, r.pvalue, a.median(), b.median(),
                     train[c].isna().mean(), test[c].isna().mean()))
    out = pd.DataFrame(rows, columns=["column", "ks_stat", "p_value", "median_train",
                                      "median_test", "missing_train", "missing_test"])
    return out.sort_values("ks_stat", ascending=False, ignore_index=True)


def chi2_drift(train: pd.DataFrame, test: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """A4. Chi-square test of level frequencies (NaN as its own level), train vs test.

    Also reports levels present in test but never seen in train.
    """
    rows = []
    for c in columns:
        a = train[c].astype("object").where(train[c].notna(), "NaN")
        b = test[c].astype("object").where(test[c].notna(), "NaN")
        tab = pd.crosstab(pd.concat([a, b]), np.r_[np.zeros(len(a)), np.ones(len(b))])
        chi2, p, _, _ = stats.chi2_contingency(tab)
        n = tab.to_numpy().sum()
        v = np.sqrt(chi2 / (n * max(1, min(tab.shape) - 1)))
        unseen = sorted(set(b) - set(a), key=str)
        rows.append((c, chi2, p, v, unseen))
    out = pd.DataFrame(rows, columns=["column", "chi2", "p_value", "cramers_v", "levels_only_in_test"])
    return out.sort_values("cramers_v", ascending=False, ignore_index=True)


def adversarial_validation(train: pd.DataFrame, test: pd.DataFrame, n_splits: int = 5,
                           seed: int = SEED, lgb_params: dict | None = None) -> dict:
    """A4. Adversarial validation: LightGBM learns train (0) vs test (1) from the inputs.

    AUC near 0.5 means no detectable drift; near 1.0 means the sets are trivially separable.
    Returns mean/fold AUCs and gain importances averaged over folds (sorted).
    """
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    X = pd.concat([train, test], axis=0).reset_index(drop=True)
    X.columns = [str(c) for c in X.columns]
    y = np.r_[np.zeros(len(train)), np.ones(len(test))]
    params = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                  verbose=-1)
    params.update(lgb_params or {})
    aucs, imp = [], np.zeros(X.shape[1])
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        m = lgb.LGBMClassifier(importance_type="gain", **params).fit(X.iloc[tr], y[tr])
        aucs.append(roc_auc_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
        imp += m.feature_importances_ / n_splits
    return {"auc_mean": float(np.mean(aucs)), "auc_folds": aucs,
            "importance": pd.Series(imp, index=X.columns).sort_values(ascending=False)}


# --------------------------------------------------------------------------------------
# A5: ColumnDropper
# --------------------------------------------------------------------------------------
class ColumnDropper(BaseEstimator, TransformerMixin):
    """A5 (FITTED-safe). Drop a fixed list of columns inside a Pipeline.

    fit() only records which input columns exist, so it learns nothing from values. Use
    ``ColumnDropper(SITE_COLUMNS)`` vs ``ColumnDropper([])`` to switch site/year columns off/on.
    Missing columns are ignored. Works on DataFrames; returns a DataFrame.
    """

    def __init__(self, columns: Sequence[str] = tuple(SITE_COLUMNS)):
        self.columns = columns

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.kept_ = [c for c in X.columns if c not in set(self.columns or [])]
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.kept_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.kept_, dtype=object)
