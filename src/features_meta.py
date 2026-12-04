"""[B] Metadata feature engineering (techniques D1-D4).

Technique map
-------------
D1  sdq_cleanup / SDQ_DERIVED ........ STATELESS  drop SDQ composites that are exact sums of subscales
D2  add_ratio_features ............... STATELESS  documented ratios and interactions
D3  age_bin / AgeBinner .............. STATELESS  (<10, 10-13, >13, missing)
    AgeNormalizer .................... FITTED     z-score SDQ scales within age bin (training-fold stats)
D4  handedness / HandednessCategorizer STATELESS  left / mixed / right from the EHQ laterality index
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data import AGE_COL, APQ_COLS, EHQ_COL, SDQ_COMPOSITES, SDQ_IMPACT, SDQ_SUBSCALES

# --------------------------------------------------------------------------------------
# D1: SDQ cleanup
# --------------------------------------------------------------------------------------
#: SDQ composites and the subscales they are the exact sum of. Verified on train-dev in the EDA
#: (every child with complete SDQ data matches exactly; see sdq_sum_check).
SDQ_SUMS = {
    "SDQ_SDQ_Externalizing": ["SDQ_SDQ_Conduct_Problems", "SDQ_SDQ_Hyperactivity"],
    "SDQ_SDQ_Internalizing": ["SDQ_SDQ_Emotional_Problems", "SDQ_SDQ_Peer_Problems"],
    "SDQ_SDQ_Difficulties_Total": ["SDQ_SDQ_Emotional_Problems", "SDQ_SDQ_Conduct_Problems",
                                   "SDQ_SDQ_Hyperactivity", "SDQ_SDQ_Peer_Problems"],
}
#: Derived sums dropped by default (redundant given the subscales).
SDQ_DERIVED = ["SDQ_SDQ_Externalizing", "SDQ_SDQ_Internalizing"]


def sdq_sum_check(df: pd.DataFrame) -> pd.DataFrame:
    """For each SDQ composite: number of complete rows and how many equal the sum of subscales."""
    rows = []
    for comp, parts in SDQ_SUMS.items():
        ok = df[[comp] + parts].notna().all(1)
        eq = (df.loc[ok, comp] == df.loc[ok, parts].sum(1)).sum()
        rows.append((comp, " + ".join(p.replace("SDQ_SDQ_", "") for p in parts), int(ok.sum()), int(eq)))
    return pd.DataFrame(rows, columns=["composite", "sum_of", "n_complete", "n_exact_sum"])


def sdq_cleanup(df: pd.DataFrame, drop_total: bool = False) -> pd.DataFrame:
    """D1 (STATELESS). Keep the SDQ subscales, the total difficulties score and the impact score;
    drop the exact-sum composites in SDQ_DERIVED (externalizing, internalizing).

    drop_total=True also drops SDQ_SDQ_Difficulties_Total (the sum of the four difficulty
    subscales), which removes the remaining perfect collinearity for linear models.
    """
    drop = list(SDQ_DERIVED) + (["SDQ_SDQ_Difficulties_Total"] if drop_total else [])
    return df.drop(columns=[c for c in drop if c in df.columns])


class SDQCleaner(BaseEstimator, TransformerMixin):
    """D1 (STATELESS) transformer wrapper around sdq_cleanup()."""

    def __init__(self, drop_total: bool = False):
        self.drop_total = drop_total

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.kept_ = list(sdq_cleanup(X.iloc[:0], self.drop_total).columns)
        return self

    def transform(self, X):
        return X[self.kept_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.kept_, dtype=object)


# --------------------------------------------------------------------------------------
# D2: ratios and interactions
# --------------------------------------------------------------------------------------
EPS = 1.0  # added to denominators of count-like scores (all >= 0) to avoid division by zero

#: name -> (description, function of the DataFrame). All per-child arithmetic, no fitting.
RATIO_FEATURES = {
    "hyper_x_age": ("SDQ hyperactivity x age at scan (hyperactivity is age-dependent)",
                    lambda d: d["SDQ_SDQ_Hyperactivity"] * d[AGE_COL]),
    "hyper_per_age": ("SDQ hyperactivity / age at scan",
                      lambda d: d["SDQ_SDQ_Hyperactivity"] / d[AGE_COL]),
    "ext_over_apq_neg": ("SDQ externalizing / (APQ inconsistent discipline + poor monitoring + 1)",
                         lambda d: d["SDQ_SDQ_Externalizing"] / (d["APQ_P_APQ_P_ID"] + d["APQ_P_APQ_P_PM"] + EPS)),
    "ext_over_apq_pos": ("SDQ externalizing / (APQ involvement + positive parenting + 1)",
                         lambda d: d["SDQ_SDQ_Externalizing"] / (d["APQ_P_APQ_P_INV"] + d["APQ_P_APQ_P_PP"] + EPS)),
    "ext_minus_int": ("SDQ externalizing - internalizing (behavioural vs emotional profile)",
                      lambda d: d["SDQ_SDQ_Externalizing"] - d["SDQ_SDQ_Internalizing"]),
    "hyper_share": ("SDQ hyperactivity / (total difficulties + 1): share of difficulties from hyperactivity",
                    lambda d: d["SDQ_SDQ_Hyperactivity"] / (d["SDQ_SDQ_Difficulties_Total"] + EPS)),
    "impact_per_difficulty": ("SDQ impact / (total difficulties + 1): impairment per difficulty point",
                              lambda d: d[SDQ_IMPACT] / (d["SDQ_SDQ_Difficulties_Total"] + EPS)),
    "prosocial_minus_conduct": ("SDQ prosocial - conduct problems",
                                lambda d: d["SDQ_SDQ_Prosocial"] - d["SDQ_SDQ_Conduct_Problems"]),
    "apq_neg_minus_pos": ("APQ (ID + PM + CP) - (INV + PP): net negative parenting",
                          lambda d: d["APQ_P_APQ_P_ID"] + d["APQ_P_APQ_P_PM"] + d["APQ_P_APQ_P_CP"]
                          - d["APQ_P_APQ_P_INV"] - d["APQ_P_APQ_P_PP"]),
    "parent_edu_mean": ("mean of parent 1 and parent 2 education (ignores a missing parent)",
                        lambda d: d[["Barratt_Barratt_P1_Edu", "Barratt_Barratt_P2_Edu"]].mean(1)),
}


def add_ratio_features(df: pd.DataFrame, features: Sequence[str] | None = None) -> pd.DataFrame:
    """D2 (STATELESS). Append the ratio / interaction features in RATIO_FEATURES.

    Must be called on the raw (un-dropped) SDQ columns, i.e. before sdq_cleanup, because some
    features use the externalizing / internalizing composites. NaN in any input gives NaN.
    """
    out = df.copy()
    for name in features or RATIO_FEATURES:
        out[name] = RATIO_FEATURES[name][1](df).astype(float)
    return out


class RatioFeatures(BaseEstimator, TransformerMixin):
    """D2 (STATELESS) transformer wrapper around add_ratio_features()."""

    def __init__(self, features: Sequence[str] | None = None):
        self.features = features

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return add_ratio_features(X, self.features)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(self.feature_names_in_) + list(self.features or RATIO_FEATURES), dtype=object)


# --------------------------------------------------------------------------------------
# D3: age bins and within-bin normalisation
# --------------------------------------------------------------------------------------
AGE_BIN_EDGES = (10.0, 13.0)
AGE_BIN_LABELS = ["<10", "10-13", ">13", "missing"]


def age_bin(age: pd.Series) -> pd.Series:
    """D3 (STATELESS). '<10', '10-13' (10 <= age <= 13), '>13', or 'missing'."""
    lo, hi = AGE_BIN_EDGES
    out = pd.Series(np.select([age < lo, age <= hi, age > hi], AGE_BIN_LABELS[:3], "missing"),
                    index=age.index, name="age_bin")
    return out.where(age.notna(), "missing")


class AgeBinner(BaseEstimator, TransformerMixin):
    """D3 (STATELESS). Adds an 'age_bin' column (string categories) from the age column."""

    def __init__(self, age_col: str = AGE_COL):
        self.age_col = age_col

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return X.assign(age_bin=age_bin(X[self.age_col]))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(self.feature_names_in_) + ["age_bin"], dtype=object)


class AgeNormalizer(BaseEstimator, TransformerMixin):
    """D3 (FITTED). Z-score the SDQ scales within age bin.

    fit() learns, on the training fold only, the mean and SD of each SDQ column in each age bin
    (<10, 10-13, >13, missing). transform() replaces each column by (x - mean_bin) / sd_bin.
    Bins with fewer than ``min_count`` children (or SD 0) fall back to the overall training
    mean/SD. Adds no columns; NaN stays NaN.
    """

    def __init__(self, columns: Sequence[str] | None = None, age_col: str = AGE_COL,
                 min_count: int = 10):
        self.columns = columns
        self.age_col = age_col
        self.min_count = min_count

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        cols = list(self.columns) if self.columns is not None else [
            c for c in X.columns if str(c).startswith("SDQ_")]
        self.columns_ = cols
        bins = age_bin(X[self.age_col])
        overall_mean, overall_sd = X[cols].mean(), X[cols].std(ddof=0).replace(0, 1.0)
        self.means_, self.sds_ = {}, {}
        for b in AGE_BIN_LABELS:
            sub = X.loc[bins == b, cols]
            m, s, n = sub.mean(), sub.std(ddof=0), sub.notna().sum()
            ok = (n >= self.min_count) & (s > 0)
            self.means_[b] = m.where(ok, overall_mean)
            self.sds_[b] = s.where(ok, overall_sd)
        self.means_ = pd.DataFrame(self.means_).T
        self.sds_ = pd.DataFrame(self.sds_).T
        return self

    def transform(self, X):
        out = X.copy()
        bins = age_bin(X[self.age_col])
        mu = self.means_.loc[bins.to_numpy(), self.columns_].to_numpy()
        sd = self.sds_.loc[bins.to_numpy(), self.columns_].to_numpy()
        out[self.columns_] = (X[self.columns_].to_numpy(dtype=float) - mu) / sd
        return out

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


# --------------------------------------------------------------------------------------
# D4: handedness
# --------------------------------------------------------------------------------------
HANDEDNESS_CUTOFF = 40.0


def handedness(ehq: pd.Series, cutoff: float = HANDEDNESS_CUTOFF) -> pd.Series:
    """D4 (STATELESS). EHQ laterality index -> 'left' (< -cutoff), 'right' (> cutoff),
    'mixed' (in between) or NaN if missing."""
    out = pd.Series(np.select([ehq < -cutoff, ehq > cutoff], ["left", "right"], "mixed"),
                    index=ehq.index, name="handedness", dtype=object)
    return out.where(ehq.notna(), np.nan)


class HandednessCategorizer(BaseEstimator, TransformerMixin):
    """D4 (STATELESS). Adds a 'handedness' column from the EHQ laterality index."""

    def __init__(self, cutoff: float = HANDEDNESS_CUTOFF, ehq_col: str = EHQ_COL):
        self.cutoff = cutoff
        self.ehq_col = ehq_col

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return X.assign(handedness=handedness(X[self.ehq_col], self.cutoff))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(self.feature_names_in_) + ["handedness"], dtype=object)


def engineer_meta(df: pd.DataFrame, drop_total: bool = False) -> pd.DataFrame:
    """All STATELESS D-steps in order: D2 ratios -> D1 SDQ cleanup -> D3 age bin -> D4 handedness."""
    out = add_ratio_features(df)
    out = sdq_cleanup(out, drop_total=drop_total)
    out["age_bin"] = age_bin(out[AGE_COL])
    out["handedness"] = handedness(out[EHQ_COL])
    return out


__all__ = ["SDQ_SUMS", "SDQ_DERIVED", "sdq_sum_check", "sdq_cleanup", "SDQCleaner", "RATIO_FEATURES",
           "add_ratio_features", "RatioFeatures", "age_bin", "AgeBinner", "AgeNormalizer",
           "handedness", "HandednessCategorizer", "engineer_meta", "APQ_COLS", "SDQ_SUBSCALES",
           "SDQ_COMPOSITES"]
