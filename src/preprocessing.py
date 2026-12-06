"""[A] Metadata preprocessing: missing values (B1-B6), encoding (C1-C5) and scaling (G1-G2).

Every FITTED step is an sklearn transformer, so it is refit on the training rows of each fold
when it sits inside a Pipeline. ``make_meta_pipeline`` assembles any combination into one
ColumnTransformer with pandas output.

Technique map
-------------
B1  median / most-frequent imputation ........ FITTED   make_imputer('median')
B2  + missing-indicator columns ............. FITTED   make_imputer('indicator')
B3  native NaN passthrough (LightGBM/XGBoost)  STATELESS make_imputer('native')
B4  KNNImputer(k=5) after scaling ........... FITTED   make_imputer('knn')
B5  IterativeImputer (metadata only) ........ FITTED   make_imputer('iterative')
B6  GroupMedianImputer (site / age-bin) ..... FITTED
C1  OneHotEncoder(handle_unknown='ignore') .. FITTED
C2  NativeCategorical (category dtype) ...... STATELESS (categories fixed from the Data Dictionary)
C3  OrderedCategoryEncoder (explicit orders)  FITTED (orders fixed, sklearn OrdinalEncoder underneath)
C4  TargetEncoder (sklearn, cross-fitted) ... FITTED
C5  OneHotEncoder(min_frequency=10) and RareLevelGrouper  FITTED
G1  StandardScaler .......................... FITTED
G2  RobustScaler, QuantileTransformer(normal) FITTED
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, OrdinalEncoder,
                                   QuantileTransformer, RobustScaler, StandardScaler,
                                   TargetEncoder)

from src.config import SEED
from src.data import (AGE_COL, EDU_LEVELS, NOMINAL_COLS, NUMERIC_COLS, OCC_LEVELS,
                      ORDINAL_COLS, SCAN_LOC_COL, SITE_COLUMNS, VALID_CODES)
from src.features_meta import age_bin

RARE_MIN_COUNT = 10

#: C3 explicit orders, from the Data Dictionary (low -> high education / occupational prestige).
ORDINAL_ORDERS = {
    "Barratt_Barratt_P1_Edu": EDU_LEVELS,
    "Barratt_Barratt_P2_Edu": EDU_LEVELS,
    "Barratt_Barratt_P1_Occ": OCC_LEVELS,
    "Barratt_Barratt_P2_Occ": OCC_LEVELS,
}


def _cols_present(cols):
    """Column selector that keeps only the listed columns present in X (keeps list order)."""
    cols = list(cols)

    def select(X):
        return [c for c in cols if c in X.columns]
    return select


# ======================================================================================
# B: missing values
# ======================================================================================
class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """B6 (FITTED). Fill NaN with the median of the child's group, learned on the training fold.

    group_col : a column of X (e.g. 'MRI_Track_Scan_Location' or 'Basic_Demos_Study_Site'), or
        'age_bin' to group by age bins (<10, 10-13, >13, missing) computed from ``age_col``.
    Groups unseen in fit, NaN groups, and groups whose median is NaN fall back to the overall
    training median. The group column is dropped from the output when drop_group=True.
    """

    def __init__(self, group_col: str = SCAN_LOC_COL, age_col: str = AGE_COL, drop_group: bool = True):
        self.group_col = group_col
        self.age_col = age_col
        self.drop_group = drop_group

    def _groups(self, X):
        if self.group_col == "age_bin" and "age_bin" not in X.columns:
            return age_bin(X[self.age_col])
        return X[self.group_col].astype(object).where(X[self.group_col].notna(), "missing")

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        drop = {self.group_col} if self.drop_group else set()
        self.columns_ = [c for c in X.columns if c not in drop and c != "age_bin"
                         and pd.api.types.is_numeric_dtype(X[c])]
        g = self._groups(X)
        self.overall_ = X[self.columns_].median()
        self.group_medians_ = X[self.columns_].groupby(g.to_numpy()).median()
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = X.copy()
        g = self._groups(X).to_numpy()
        fill = self.group_medians_.reindex(g)              # unseen group -> NaN row
        fill = fill.fillna(self.overall_)                  # fallback to overall median
        fill.index = X.index
        out[self.columns_] = X[self.columns_].fillna(fill)
        out[self.columns_] = out[self.columns_].fillna(self.overall_)
        if self.drop_group and self.group_col in out.columns:
            out = out.drop(columns=[self.group_col])
        return out

    def get_feature_names_out(self, input_features=None):
        names = [c for c in self.feature_names_in_ if not (self.drop_group and c == self.group_col)]
        return np.asarray(names, dtype=object)


def make_imputer(kind: str = "median", group_col: str = SCAN_LOC_COL, k: int = 5):
    """Numeric imputer for technique B1-B6.

    'median' (B1), 'indicator' (B2: median + missing-indicator columns), 'native' (B3: keep NaN
    for LightGBM/XGBoost/CatBoost), 'knn' (B4: StandardScaler -> KNNImputer(k)), 'iterative'
    (B5: IterativeImputer, random_state=SEED), 'group' (B6: GroupMedianImputer by group_col).
    """
    if kind == "median":
        return SimpleImputer(strategy="median")
    if kind == "indicator":
        return SimpleImputer(strategy="median", add_indicator=True)
    if kind == "native":
        return "passthrough"
    if kind == "knn":
        return Pipeline([("scale", StandardScaler()), ("knn", KNNImputer(n_neighbors=k))])
    if kind == "iterative":
        return IterativeImputer(random_state=SEED, max_iter=10, sample_posterior=False)
    if kind == "group":
        return GroupMedianImputer(group_col=group_col)
    raise ValueError(f"unknown imputer {kind!r}")


def make_categorical_imputer(kind: str = "most_frequent"):
    """B1 for categoricals: most-frequent level (FITTED)."""
    return SimpleImputer(strategy="most_frequent")


# ======================================================================================
# C: encoding
# ======================================================================================
class NativeCategorical(BaseEstimator, TransformerMixin):
    """C2 (STATELESS). Cast categorical columns to pandas 'category' dtype for LightGBM/CatBoost.

    Categories come from ``categories`` (default: the documented codes in VALID_CODES), not from
    the data, so train and test always share the same category list and nothing is learned.
    Values outside the list become NaN; NaN stays NaN (handled natively by the model).
    Columns without a known list keep their observed values cast to 'category'.
    """

    def __init__(self, categories: dict | None = None):
        self.categories = categories

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(pd.DataFrame(X).columns, dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        cats = VALID_CODES if self.categories is None else self.categories
        for c in X.columns:
            if c in cats:
                X[c] = pd.Categorical(X[c], categories=cats[c])
            else:
                X[c] = X[c].astype("category")
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class OrderedCategoryEncoder(BaseEstimator, TransformerMixin):
    """C3 (FITTED). Map ordered categorical codes to ranks 0..k-1 with explicit orders.

    orders : {column: [lowest, ..., highest]} (default ORDINAL_ORDERS from the Data Dictionary).
    Columns of X not in ``orders`` pass through unchanged, so it can sit at the head of a numeric
    branch. Unknown codes and NaN become NaN (to be imputed later).
    """

    def __init__(self, orders: dict | None = None):
        self.orders = orders

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        orders = ORDINAL_ORDERS if self.orders is None else self.orders
        self.cols_ = [c for c in X.columns if c in orders]
        self.encoder_ = None
        if self.cols_:
            self.encoder_ = OrdinalEncoder(
                categories=[list(map(float, orders[c])) for c in self.cols_],
                handle_unknown="use_encoded_value", unknown_value=np.nan,
                encoded_missing_value=np.nan).fit(X[self.cols_].astype(float))
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if self.encoder_ is not None:
            X[self.cols_] = self.encoder_.transform(X[self.cols_].astype(float))
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class RareLevelGrouper(BaseEstimator, TransformerMixin):
    """C5 (FITTED). Replace levels seen in fewer than ``min_count`` training children by 'rare'.

    Levels unseen in fit are also mapped to 'rare'. NaN stays NaN. Output columns are strings
    (object dtype), ready for a OneHotEncoder.
    """

    def __init__(self, min_count: int = RARE_MIN_COUNT, rare_label: str = "rare"):
        self.min_count = min_count
        self.rare_label = rare_label

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.frequent_ = {}
        for c in X.columns:
            vc = X[c].dropna().astype(str).value_counts()
            self.frequent_[c] = set(vc.index[vc >= self.min_count])
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = pd.DataFrame(index=X.index)
        for c in self.feature_names_in_:
            s = X[c].astype(object).where(X[c].isna(), X[c].astype(str))
            keep = s.isna() | s.isin(self.frequent_[c])
            out[c] = s.where(keep, self.rare_label)
        return out

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def _to_str(X):
    """Categorical codes -> strings (NaN kept) so encoders see one consistent type."""
    X = pd.DataFrame(X)
    return X.astype(object).where(X.isna(), X.astype(str))


def make_encoder(kind: str = "onehot", impute: str = "most_frequent", min_frequency: int = RARE_MIN_COUNT,
                 seed: int = SEED):
    """Encoder for nominal columns (techniques C1-C5).

    'onehot' (C1), 'onehot_rare' (C5: OneHotEncoder(min_frequency)), 'rare_group' (C5:
    RareLevelGrouper -> one-hot), 'ordinal' (codes -> integers, unknown -> NaN; for trees),
    'target' (C4: sklearn TargetEncoder, cross-fitted inside fit_transform), 'native' (C2).
    impute : 'most_frequent' fills NaN first (B1); 'keep' leaves NaN as its own level.
    """
    steps = []
    if kind == "native":
        return NativeCategorical()
    if impute == "most_frequent":
        steps.append(("impute", SimpleImputer(strategy="most_frequent")))
    steps.append(("str", FunctionTransformer(_to_str, feature_names_out="one-to-one")))
    if kind == "onehot":
        steps.append(("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)))
    elif kind == "onehot_rare":
        steps.append(("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                              min_frequency=min_frequency, sparse_output=False)))
    elif kind == "rare_group":
        steps += [("rare", RareLevelGrouper(min_count=min_frequency)),
                  ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    elif kind == "ordinal":
        steps.append(("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                unknown_value=np.nan, encoded_missing_value=np.nan)))
    elif kind == "target":
        steps.append(("target", TargetEncoder(target_type="binary", random_state=seed)))
    else:
        raise ValueError(f"unknown encoder {kind!r}")
    return Pipeline(steps)


# ======================================================================================
# G1-G2: scaling
# ======================================================================================
def make_scaler(kind: str | None = "standard", n_quantiles: int = 200):
    """'standard' (G1), 'robust' / 'quantile' (G2: QuantileTransformer(output='normal')), None."""
    if kind in (None, "none", "passthrough"):
        return "passthrough"
    if kind == "standard":
        return StandardScaler()
    if kind == "robust":
        return RobustScaler()
    if kind == "quantile":
        return QuantileTransformer(output_distribution="normal", n_quantiles=n_quantiles,
                                   random_state=SEED)
    raise ValueError(f"unknown scaler {kind!r}")


# ======================================================================================
# Assembly
# ======================================================================================
DEFAULTS = {
    "linear": {"impute": "median", "encode": "onehot", "scale": "standard"},
    "tree": {"impute": "native", "encode": "native", "scale": None},
}


def make_meta_pipeline(kind: str = "linear", impute: str | None = None, encode: str | None = None,
                       scale: str | None = "default", numeric_cols: Sequence[str] | None = None,
                       nominal_cols: Sequence[str] | None = None,
                       ordinal_cols: Sequence[str] | None = None, drop_site: bool = False,
                       group_col: str = SCAN_LOC_COL, min_frequency: int = RARE_MIN_COUNT,
                       ordinal_as: str = "rank") -> ColumnTransformer:
    """Build one ColumnTransformer for the metadata from techniques B, C and G1/G2.

    kind : 'linear' (defaults: median impute, one-hot, StandardScaler) or 'tree' (defaults:
        native NaN, native category dtype, no scaling).
    impute : 'median' | 'indicator' | 'native' | 'knn' | 'iterative' | 'group'
    encode : 'onehot' | 'onehot_rare' | 'rare_group' | 'ordinal' | 'target' | 'native'
        (applies to nominal columns).
    scale : 'standard' | 'robust' | 'quantile' | None ('default' uses the kind's default).
    ordinal_as : 'rank' maps Barratt codes to ranks with explicit orders (C3) inside the numeric
        branch; 'nominal' treats them as nominal columns instead.
    drop_site : remove SITE_COLUMNS (enrol year, study site, scan location) from every branch.

    Columns not listed are dropped. Lists default to NUMERIC_COLS, NOMINAL_COLS and
    ORDINAL_COLS and are filtered to the columns present in X at fit time.
    The numeric branch is: C3 ranks -> imputer -> scaler.
    """
    d = DEFAULTS[kind]
    impute = impute or d["impute"]
    encode = encode or d["encode"]
    scale = d["scale"] if scale == "default" else scale

    numeric_cols = list(NUMERIC_COLS if numeric_cols is None else numeric_cols)
    nominal_cols = list(NOMINAL_COLS if nominal_cols is None else nominal_cols)
    ordinal_cols = list(ORDINAL_COLS if ordinal_cols is None else ordinal_cols)
    if ordinal_as == "nominal":
        nominal_cols, ordinal_cols = nominal_cols + ordinal_cols, []
    if drop_site:
        numeric_cols = [c for c in numeric_cols if c not in SITE_COLUMNS]
        nominal_cols = [c for c in nominal_cols if c not in SITE_COLUMNS]

    num_steps = []
    if ordinal_cols:
        num_steps.append(("ordinal", OrderedCategoryEncoder()))
    num_branch_cols = numeric_cols + ordinal_cols
    if impute == "group":
        if group_col != "age_bin" and group_col not in num_branch_cols:
            num_branch_cols = num_branch_cols + [group_col]
        elif group_col == "age_bin" and AGE_COL not in num_branch_cols:
            raise ValueError("group_col='age_bin' needs the age column in numeric_cols")
    imp = make_imputer(impute, group_col=group_col)
    if imp != "passthrough":
        num_steps.append(("impute", imp))
    sc = make_scaler(scale)
    if sc != "passthrough":
        num_steps.append(("scale", sc))
    if not num_steps:
        num_steps.append(("identity", FunctionTransformer(feature_names_out="one-to-one")))

    # 'native' keeps NaN for the model. With 'indicator', NaN is kept as its own level for the
    # encoders that turn it into a column (one-hot) or a value (target); 'ordinal' would leave a
    # raw NaN, so it is imputed instead.
    keep_nan = impute == "native" or (impute == "indicator" and encode != "ordinal")
    cat_impute = "keep" if keep_nan else "most_frequent"
    enc = make_encoder(encode, impute=cat_impute, min_frequency=min_frequency)

    transformers = []
    if num_branch_cols:
        transformers.append(("num", Pipeline(num_steps), _cols_present(num_branch_cols)))
    if nominal_cols:
        transformers.append(("cat", enc, _cols_present(nominal_cols)))
    ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")


def clone_pipeline(p):
    """sklearn.clone, re-exported for notebooks."""
    return clone(p)


# ======================================================================================
# meta_spec: ModelSpec factory on the cleaned metadata block (used by experiments A, B, C)
# ======================================================================================
META_BLOCKS = ["meta_clean"]
META_MODELS = ("lr", "lgbm")
META_IMPUTE = ("median", "indicator", "native", "knn", "iterative", "group")
META_ENCODE = ("onehot", "native", "ordinal", "target", "rare")
META_SCALE = ("standard", "robust", "quantile", "none")

#: Family defaults used when an argument of meta_spec is left as None.
META_FAMILY_DEFAULTS = {
    "lr": {"impute": "median", "encode": "onehot", "scale": "standard"},
    "lgbm": {"impute": "native", "encode": "native", "scale": "none"},
}
_ENCODE_TO_MAKE = {"onehot": "onehot", "native": "native", "ordinal": "ordinal", "target": "target",
                   "rare": "rare_group"}


def _check_meta_args(model: str, impute: str, encode: str, scale: str) -> None:
    """Raise ValueError for an unknown option or a combination the model family cannot use."""
    for name, val, allowed in (("model", model, META_MODELS), ("impute", impute, META_IMPUTE),
                               ("encode", encode, META_ENCODE), ("scale", scale, META_SCALE)):
        if val not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {val!r}")
    if model == "lr":
        if impute == "native":
            raise ValueError("impute='native' leaves NaN in the data, which LogisticRegression cannot "
                             "fit; use median, indicator, knn, iterative or group")
        if encode == "native":
            raise ValueError("encode='native' (category dtype) is for LightGBM; use onehot, ordinal, "
                             "target or rare with 'lr'")
    elif scale != "none":
        raise ValueError(f"scale={scale!r} has no effect on LightGBM (trees are invariant to monotone "
                         "scaling); use scale='none' so that identical models are not run twice")


def meta_spec(target: str, model: str = "lr", impute: str | None = None, encode: str | None = None,
              scale: str | None = None, drop_site: bool = False):
    """ModelSpec on the ``meta_clean`` block with a chosen preprocessing variant.

    target : 'adhd' or 'sex' (only used in the spec name; the pipeline is target-agnostic).
    model : 'lr' = LogisticRegression(max_iter=5000, random_state=SEED);
        'lgbm' = the reference LightGBM settings (reference.py).
    impute : 'median' | 'indicator' | 'native' | 'knn' | 'iterative' | 'group' (numeric columns).
    encode : 'onehot' | 'native' | 'ordinal' | 'target' | 'rare' (nominal columns; 'rare' groups
        levels seen in fewer than RARE_MIN_COUNT training children, then one-hot).
    scale : 'standard' | 'robust' | 'quantile' | 'none' (linear model only).
    drop_site : drop enrol year, study site and scan location.
    A None argument takes the family default (lr: median / onehot / standard; lgbm: native /
    native / none). Invalid combinations (native NaN or native categoricals with 'lr', scaling with
    'lgbm') raise ValueError. For 'lgbm' with a non-native imputer the nominal columns keep NaN
    natively when encode='native'.
    """
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression

    from src.config import N_JOBS
    from src.features import BlockSelector
    from src.spec import ModelSpec

    if target not in ("adhd", "sex"):
        raise ValueError("target must be 'adhd' or 'sex'")
    if model not in META_MODELS:
        raise ValueError(f"model must be one of {META_MODELS}, got {model!r}")
    d = META_FAMILY_DEFAULTS[model]
    impute, encode, scale = impute or d["impute"], encode or d["encode"], scale or d["scale"]
    _check_meta_args(model, impute, encode, scale)

    kind = "linear" if model == "lr" else "tree"
    name = f"meta-{model}-{impute}-{encode}-{scale}{'-nosite' if drop_site else ''}-{target}"

    def make():
        pre = make_meta_pipeline(kind=kind, impute=impute, encode=_ENCODE_TO_MAKE[encode], scale=scale,
                                 drop_site=drop_site)
        steps = [("blocks", BlockSelector(META_BLOCKS)), ("meta", pre)]
        if model == "lr" and encode == "ordinal":
            # a level unseen in the training rows is encoded as NaN; LogisticRegression cannot take it
            steps.append(("post_impute", SimpleImputer(strategy="median").set_output(transform="pandas")))
        if model == "lr":
            est = LogisticRegression(max_iter=5000, random_state=SEED)
        else:
            est = LGBMClassifier(random_state=SEED, n_jobs=N_JOBS, deterministic=True,
                                 force_row_wise=True, verbose=-1)
        return Pipeline(steps + [("model", est)])

    notes = (f"{model} on meta_clean: impute={impute}, encode={encode}, scale={scale}, "
             f"site columns {'dropped' if drop_site else 'kept'}")
    return ModelSpec(name=name, blocks=list(META_BLOCKS), make=make, notes=notes)


# ======================================================================================
# Recommendation for B and C
# ======================================================================================
#: Phase 1 recommendation per model family. A variant replaces the family default only if its mean
#: project score beats the default's, under the SAME sample-weight / threshold settings (2x, nested),
#: by more than one fold SD of the default row. Otherwise the simpler default stays.
#:
#: lgbm (default row E17-lgbm-native = E18-keep = PPC-lgbm-native, 0.7175 +/- 0.0248):
#:   impute  native    median E17-lgbm-median +0.0024, indicator E17-lgbm-indicator +0.0109, KNN
#:                     PPB-lgbm-knn +0.0030, iterative PPB-lgbm-iterative +0.0138, group PPB-lgbm-group
#:                     -0.0023: none beats one SD (0.0248).
#:   encode  native    one-hot PPC-lgbm-onehot +0.0030, ordinal PPC-lgbm-ordinal +0.0043, target
#:                     PPC-lgbm-target -0.0010: none beats one SD.
#:   scale   none      (trees are invariant to monotone scaling; not a tested option).
#:   site    dropped   E18-drop +0.0021 over E18-keep: not worse, and E42 shows no benefit from keeping
#:                     them. DESIGN DECISION, see the note below RECOMMENDED_META.
#:   calibration isotonic  E29-lgbm-native-isotonic 0.7530 vs 0.7175 (+0.0355 > one SD 0.0248); sigmoid
#:                     E29-lgbm-native-sigmoid +0.0352 is the same within noise, and the same holds for
#:                     the indicator spec (E29-lgbm-isotonic +0.0388, E29-lgbm-sigmoid +0.0327 vs
#:                     E29-lgbm-none). Corrected paired t-test p = 0.14 (A_paired_tests_phase1.csv), so
#:                     this is the weakest of the choices; the gain comes from Sex_F F1 moving toward the
#:                     all-female prediction (see results/A_phase1_summary.md).
#:
#: lr (default row E17-lr-median = E18-lr-keep = PPC-lr-onehot, 0.7582 +/- 0.0121):
#:   impute  median    indicator E17-lr-indicator -0.0008, KNN PPB-lr-knn -0.0026, iterative
#:                     PPB-lr-iterative +0.0040, group PPB-lr-group -0.0012: none beats one SD (0.0121).
#:   encode  onehot    ordinal PPC-lr-ordinal +0.0031, rare-level grouping PPC-lr-rare -0.0027.
#:   scale   standard  robust PPG-lr-robust +0.0014, quantile PPG-lr-quantile -0.0101.
#:   site    dropped   E18-lr-drop +0.0034 over E18-lr-keep: not worse (below one SD); same design
#:                     decision as above.
#:   calibration none  E29-lr-isotonic +0.0014 and E29-lr-sigmoid +0.0018 over the default (on the
#:                     dropped-site spec), and -0.0020 / -0.0016 against its uncalibrated E29-lr-none:
#:                     logistic-regression probabilities are already usable.
#:
#: drop_site=True (both families) is a DESIGN DECISION, not a learned parameter: enrol year, study site and
#: scan location are removed because the competition test children come from other years and sites. The
#: train-only evidence is that E18-drop and E18-lr-drop are not worse than E18-keep and E18-lr-keep in CV,
#: and that E42 leave-one-site-out shows no benefit from keeping the columns. The adversarial-validation
#: check (PP-A drift: AUC 1.00 with these columns, 0.83 without) used only the INPUTS of the unlabeled
#: competition test set, never its labels. This must be disclosed in the report.
RECOMMENDED_META = dict(
    lr=dict(impute="median", encode="onehot", scale="standard", calibration="none", drop_site=True),
    lgbm=dict(impute="native", encode="native", scale="none", calibration="isotonic", drop_site=True),
)


def recommended_meta_spec(target: str, model: str = "lgbm", calibrate: bool = True):
    """The recommended metadata preprocessing for ``model`` ('lr' | 'lgbm') as a ModelSpec.

    Values come from RECOMMENDED_META. Evidence (row ids): lgbm keeps native NaN and native categoricals
    (E17-lgbm-*, PPB-lgbm-*, PPC-lgbm-*, E18-*: no variant beats one fold SD) and is calibrated with isotonic
    regression (E29-lgbm-native-isotonic, E29-lgbm-isotonic); lr keeps median / one-hot / standard scaler
    (E17-lr-*, PPB-lr-*, PPC-lr-*, PPG-lr-*, E18-lr-*) without calibration (E29-lr-*). Details in
    results/A_phase1_summary.md. Both families drop the site columns (enrol year, study site, scan
    location; drop_site=True in RECOMMENDED_META): a design decision made because the test children come
    from other years and sites, supported by E18-drop / E18-lr-drop not being worse than the keep rows and
    by E42 (no benefit from keeping them). The adversarial-validation check behind it used only the inputs
    of the unlabeled competition test set, never labels, and must be disclosed in the report; it is not a
    learned parameter. calibrate=False skips the calibration wrapper (final step wrapped in
    CalibratedClassifierCV by calibration.calibrated), which only the lgbm recommendation uses.
    """
    if model not in RECOMMENDED_META:
        raise ValueError(f"model must be one of {tuple(RECOMMENDED_META)}, got {model!r}")
    rec = RECOMMENDED_META[model]
    spec = meta_spec(target, model, rec["impute"], rec["encode"], rec["scale"],
                     drop_site=rec["drop_site"])
    if calibrate and rec["calibration"] != "none":
        from src.calibration import calibrated
        spec = calibrated(spec, rec["calibration"])
    return spec
