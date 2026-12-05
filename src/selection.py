"""[C] Dimensionality reduction and feature selection (techniques F1-F8). ALL FITTED.

Every step learns from the rows passed to fit() only, so inside a Pipeline it is refit on the
training rows of each fold. Builders return sklearn objects with SEED fixed.

Technique map
-------------
F1  make_variance_threshold ........ VarianceThreshold
F2  make_pca ....................... PCA(n_components in 50/100/200/400), random_state=SEED
F3  make_kbest ..................... SelectKBest(f_classif | mutual_info_classif)
F4  make_l1_selector ............... SelectFromModel(LogisticRegression(l1 | elasticnet, saga))
F5  PLSTransformer ................. PLSRegression scores (n_components)
F6  make_ica, NMFTransformer ....... FastICA; NMF on edges shifted to be non-negative
F7  BorutaSelector ................. BorutaPy + RandomForest (run after F3 to ~1,000 edges)
F8  StabilitySelector .............. keep features chosen in >= 70% of bootstrap / fold refits
"""
from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import NMF, PCA, FastICA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (SelectFromModel, SelectKBest, SelectorMixin, VarianceThreshold,
                                       f_classif, mutual_info_classif)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.config import N_JOBS, SEED

PCA_SIZES = (50, 100, 200, 400)


def make_variance_threshold(threshold: float = 0.0) -> VarianceThreshold:
    """F1. Drop features whose training-fold variance is <= threshold."""
    return VarianceThreshold(threshold)


def make_pca(n_components: int = 100, whiten: bool = False, seed: int = SEED) -> PCA:
    """F2. PCA with n_components (try PCA_SIZES = 50/100/200/400); capped at n_samples by sklearn."""
    return PCA(n_components=n_components, whiten=whiten, svd_solver="randomized", random_state=seed)


def make_kbest(k: int = 1000, score: str = "f_classif", seed: int = SEED) -> SelectKBest:
    """F3. Univariate selection of the k best features ('f_classif' or 'mutual_info')."""
    if score == "f_classif":
        func = f_classif
    elif score in ("mutual_info", "mutual_info_classif"):
        func = partial(mutual_info_classif, random_state=seed)
    else:
        raise ValueError("score must be 'f_classif' or 'mutual_info'")
    return SelectKBest(func, k=k)


def make_l1_selector(penalty: str = "l1", C: float = 0.1, l1_ratio: float = 0.5,
                     max_iter: int = 2000, seed: int = SEED, threshold=1e-10) -> SelectFromModel:
    """F4. Keep features with non-zero coefficients of an L1 / elastic-net logistic regression
    (solver='saga'). Inputs should be scaled first. class_weight='balanced'."""
    lr = LogisticRegression(penalty=penalty, C=C, solver="saga", max_iter=max_iter,
                            l1_ratio=l1_ratio if penalty == "elasticnet" else None,
                            class_weight="balanced", random_state=seed)
    return SelectFromModel(lr, threshold=threshold)


class PLSTransformer(BaseEstimator, TransformerMixin):
    """F5 (FITTED, supervised). Partial least squares: project X onto the n_components directions
    that best covary with y (learned on the training fold). Output = PLS x-scores."""

    def __init__(self, n_components: int = 10, scale: bool = True):
        self.n_components = n_components
        self.scale = scale

    def fit(self, X, y):
        self.pls_ = PLSRegression(n_components=self.n_components, scale=self.scale)
        self.pls_.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        self.n_features_in_ = np.shape(X)[1]
        return self

    def transform(self, X):
        return self.pls_.transform(np.asarray(X, dtype=float))

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"pls{i}" for i in range(self.n_components)], dtype=object)


def make_ica(n_components: int = 50, seed: int = SEED) -> FastICA:
    """F6. FastICA independent components (whiten='unit-variance')."""
    return FastICA(n_components=n_components, whiten="unit-variance", max_iter=1000, random_state=seed)


class NMFTransformer(BaseEstimator, TransformerMixin):
    """F6 (FITTED). NMF on edges shifted to be non-negative.

    X + shift is used; shift=1.0 suits Pearson correlations (>= -1). With shift='auto' the shift
    is -min(X_train) learned in fit. Values still negative at transform time are clipped to 0.
    """

    def __init__(self, n_components: int = 50, shift=1.0, max_iter: int = 500, seed: int = SEED):
        self.n_components = n_components
        self.shift = shift
        self.max_iter = max_iter
        self.seed = seed

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.shift_ = float(-X.min()) if self.shift == "auto" else float(self.shift)
        self.nmf_ = NMF(n_components=self.n_components, init="nndsvda", max_iter=self.max_iter,
                        random_state=self.seed).fit(np.clip(X + self.shift_, 0, None))
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return self.nmf_.transform(np.clip(np.asarray(X, dtype=float) + self.shift_, 0, None))

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"nmf{i}" for i in range(self.n_components)], dtype=object)


class BorutaSelector(BaseEstimator, SelectorMixin):
    """F7 (FITTED). Boruta all-relevant selection with a RandomForest.

    Each iteration compares feature importances with shuffled 'shadow' copies; features that
    beat the shadows significantly are confirmed. Expensive: run it after F3 has cut the 19,900
    edges to ~1,000. ``keep_tentative`` also keeps undecided features.
    """

    def __init__(self, n_estimators="auto", max_depth: int = 5, max_iter: int = 100,
                 keep_tentative: bool = False, seed: int = SEED, n_jobs: int = N_JOBS):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_iter = max_iter
        self.keep_tentative = keep_tentative
        self.seed = seed
        self.n_jobs = n_jobs

    def fit(self, X, y):
        from boruta import BorutaPy
        rf = RandomForestClassifier(max_depth=self.max_depth, class_weight="balanced",
                                    n_jobs=self.n_jobs, random_state=self.seed)
        self.boruta_ = BorutaPy(rf, n_estimators=self.n_estimators, max_iter=self.max_iter,
                                random_state=self.seed, verbose=0)
        self.boruta_.fit(np.asarray(X, dtype=float), np.asarray(y))
        self.support_ = self.boruta_.support_.copy()
        if self.keep_tentative:
            self.support_ |= self.boruta_.support_weak_
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = np.shape(X)[1]
        return self

    def _get_support_mask(self):
        return self.support_


class StabilitySelector(BaseEstimator, SelectorMixin):
    """F8 (FITTED). Stability selection around any selector.

    Refits ``selector`` (anything with get_support(), e.g. make_kbest or make_l1_selector) on
    ``n_resamples`` bootstrap samples (resampling='bootstrap', stratified on y) or on the training
    parts of an inner StratifiedKFold (resampling='folds'), all inside the rows given to fit().
    Keeps features selected in at least ``threshold`` (default 70%) of runs; the per-feature
    selection frequencies are exposed as ``frequencies_``.
    """

    def __init__(self, selector=None, n_resamples: int = 20, threshold: float = 0.7,
                 resampling: str = "bootstrap", sample_fraction: float = 1.0, seed: int = SEED):
        self.selector = selector
        self.n_resamples = n_resamples
        self.threshold = threshold
        self.resampling = resampling
        self.sample_fraction = sample_fraction
        self.seed = seed

    def _splits(self, y):
        n = len(y)
        rng = np.random.default_rng(self.seed)
        if self.resampling == "folds":
            skf = StratifiedKFold(self.n_resamples, shuffle=True, random_state=self.seed)
            for tr, _ in skf.split(np.zeros(n), y):
                yield tr
        elif self.resampling == "bootstrap":
            classes = np.unique(y)
            for _ in range(self.n_resamples):
                idx = [rng.choice(np.where(y == c)[0], size=int(round(self.sample_fraction * (y == c).sum())),
                                  replace=True) for c in classes]
                yield np.concatenate(idx)
        else:
            raise ValueError("resampling must be 'bootstrap' or 'folds'")

    def fit(self, X, y):
        Xa, y = np.asarray(X, dtype=float), np.asarray(y)
        sel = self.selector if self.selector is not None else make_kbest(k=min(100, Xa.shape[1]))
        counts = np.zeros(Xa.shape[1])
        runs = 0
        for idx in self._splits(y):
            counts += clone(sel).fit(Xa[idx], y[idx]).get_support()
            runs += 1
        self.frequencies_ = counts / runs
        self.support_ = self.frequencies_ >= self.threshold
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            self.frequencies_ = pd.Series(self.frequencies_, index=X.columns)
        self.n_features_in_ = Xa.shape[1]
        return self

    def _get_support_mask(self):
        return np.asarray(self.support_)
