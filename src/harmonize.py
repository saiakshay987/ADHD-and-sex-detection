"""[C] Fold-safe site harmonization and confound removal (techniques G4, G5; G3 re-exported).

Both transformers take a DataFrame holding the features plus the covariate columns (site, age),
learn everything from the training rows in fit(), and return only the feature columns. Use
``with_covariates(edges, meta)`` to build that DataFrame. The target labels are never allowed
as covariates (a ValueError is raised), because that would leak the answer into the features.

Technique map
-------------
G3  SubjectZScorer / subject_zscore (re-exported from connectome) . STATELESS
G4  FoldSafeComBat (neuroHarmonize; SiteLocationScale fallback) .. FITTED
G5  ConfoundRegressor (per-feature OLS on age + site dummies) .... FITTED
"""
from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import TARGETS
from src.connectome import SubjectZScorer, subject_zscore  # noqa: F401  (G3 re-export)
from src.data import AGE_COL, SCAN_LOC_COL


def with_covariates(features: pd.DataFrame, meta: pd.DataFrame,
                    covariates: Sequence[str] = (SCAN_LOC_COL, AGE_COL)) -> pd.DataFrame:
    """Put covariate columns from ``meta`` in front of ``features`` (same index)."""
    return pd.concat([meta.loc[features.index, list(covariates)], features], axis=1)


def _check_no_target(cols):
    bad = [c for c in cols if c in TARGETS]
    if bad:
        raise ValueError(f"target label(s) {bad} cannot be used as covariates (label leakage)")


class _CovariateMixin:
    """Shared handling of site / numeric covariates (NaN filled with training statistics)."""

    def _prepare_fit(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a DataFrame with the covariate columns")
        _check_no_target([self.site_col, *self.covariate_cols])
        self.feature_cols_ = [c for c in X.columns if c != self.site_col and c not in self.covariate_cols]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        site = X[self.site_col]
        self.site_fill_ = site.mode().iloc[0]
        self.cov_fill_ = X[list(self.covariate_cols)].median()
        return self._site(X), self._covs(X)

    def _site(self, X):
        return X[self.site_col].fillna(self.site_fill_).to_numpy()

    def _covs(self, X):
        return X[list(self.covariate_cols)].fillna(self.cov_fill_).to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_cols_, dtype=object)

    def _wrap(self, X, values):
        return pd.DataFrame(values, index=X.index, columns=self.feature_cols_)


class FoldSafeComBat(_CovariateMixin, BaseEstimator, TransformerMixin):
    """G4 (FITTED). ComBat site harmonization learned on the training fold only.

    fit(): neuroHarmonize.harmonizationLearn on the training rows, with covariates SITE
        (``site_col``, default scan location) and ``covariate_cols`` (default age at scan) whose
        effects are preserved. Missing site -> training-mode site; missing age -> training median.
    transform(): applies the learned location/scale parameters to new children. The model is
        applied directly from the learned parameters (B_hat, var_pooled, gamma*, delta*), because
        neuroHarmonize.harmonizationApply builds a wrong design matrix when the new batch does not
        contain every training site. Raises ValueError for sites unseen in fit.
    The target label is never a covariate (ValueError if requested).

    Fallback: if neuroHarmonize cannot be imported (or backend='simple'), a per-site
    location/scale adjustment (SiteLocationScale) learned on the training fold is used instead.
    """

    def __init__(self, site_col: str = SCAN_LOC_COL, covariate_cols: Sequence[str] = (AGE_COL,),
                 eb: bool = True, backend: str = "auto"):
        self.site_col = site_col
        self.covariate_cols = covariate_cols
        self.eb = eb
        self.backend = backend

    def fit(self, X, y=None):
        site, covs = self._prepare_fit(X)
        data = X[self.feature_cols_].to_numpy(dtype=float)
        backend = self.backend
        if backend == "auto":
            try:
                import neuroHarmonize  # noqa: F401
                backend = "neuroHarmonize"
            except ImportError:
                backend = "simple"
        self.backend_ = backend
        if backend == "simple":
            self.simple_ = SiteLocationScale().fit_arrays(data, site)
            self.sites_ = self.simple_.sites_
            return self
        from neuroHarmonize import harmonizationLearn
        cov = pd.DataFrame(covs, columns=[f"c{i}" for i in range(covs.shape[1])])
        cov.insert(0, "SITE", site)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model, _ = harmonizationLearn(data, cov, eb=self.eb)
        self.sites_ = np.asarray(model["SITE_labels"])
        nb = len(self.sites_)
        self.grand_mean_ = model["stand_mean"][:, 0]            # (p,)
        self.beta_cov_ = model["B_hat"][nb:, :]                  # (n_cov, p)
        self.sd_pooled_ = np.sqrt(model["var_pooled"][:, 0])     # (p,)
        self.gamma_ = model["gamma_star"]                        # (n_site, p)
        self.delta_ = model["delta_star"]                        # (n_site, p)
        return self

    def _check_sites(self, site):
        unseen = sorted(set(np.asarray(pd.unique(site)).tolist()) - set(self.sites_.tolist()), key=str)
        if unseen:
            raise ValueError(f"site(s) {unseen} in column {self.site_col!r} were not seen in fit; "
                             f"ComBat cannot harmonize them (fitted sites: {self.sites_.tolist()})")

    def transform(self, X):
        site, covs = self._site(X), self._covs(X)
        self._check_sites(site)
        data = X[self.feature_cols_].to_numpy(dtype=float)
        if self.backend_ == "simple":
            return self._wrap(X, self.simple_.transform_arrays(data, site))
        j = np.searchsorted(self.sites_, site) if self.sites_.dtype.kind in "fiu" else \
            np.array([np.where(self.sites_ == s)[0][0] for s in site])
        mean = self.grand_mean_ + covs @ self.beta_cov_          # (n, p)
        s = (data - mean) / self.sd_pooled_
        adj = (s - self.gamma_[j]) / np.sqrt(self.delta_[j])
        return self._wrap(X, adj * self.sd_pooled_ + mean)


class SiteLocationScale:
    """G4 fallback (FITTED). Per site and feature: (x - mean_site) / sd_site * sd_pool + mean_pool.

    Simpler than ComBat (no covariate preservation, no empirical Bayes shrinkage). Used when
    neuroHarmonize is unavailable.
    """

    def fit_arrays(self, data, site):
        self.sites_ = np.unique(site)
        self.mean_pool_, self.sd_pool_ = data.mean(0), data.std(0) + 1e-12
        self.mean_ = {s: data[site == s].mean(0) for s in self.sites_}
        self.sd_ = {s: data[site == s].std(0) + 1e-12 for s in self.sites_}
        return self

    def transform_arrays(self, data, site):
        out = np.empty_like(data, dtype=float)
        for s in np.unique(site):
            m = site == s
            out[m] = (data[m] - self.mean_[s]) / self.sd_[s] * self.sd_pool_ + self.mean_pool_
        return out


class ConfoundRegressor(_CovariateMixin, BaseEstimator, TransformerMixin):
    """G5 (FITTED). Regress every feature on age (+ site dummies) and keep the residuals.

    fit() estimates, on the training fold only, one OLS fit per feature with design
    [1, covariate_cols, one-hot(site) without the first training level]. transform() subtracts
    the predicted part from any child. Missing covariates are filled with training statistics;
    a site unseen in fit gets all-zero dummies (the reference site) and a warning.
    Set site_col=None to regress on the numeric covariates only.
    """

    def __init__(self, site_col: str | None = SCAN_LOC_COL, covariate_cols: Sequence[str] = (AGE_COL,)):
        self.site_col = site_col
        self.covariate_cols = covariate_cols

    def _design(self, X):
        parts = [np.ones((len(X), 1)), self._covs(X)]
        if self.site_col is not None:
            site = self._site(X)
            unseen = set(pd.unique(site)) - set(self.sites_.tolist())
            if unseen:
                warnings.warn(f"ConfoundRegressor: unseen site(s) {sorted(unseen, key=str)} treated as reference")
            parts.append((site[:, None] == self.sites_[None, 1:]).astype(float))
        return np.hstack(parts)

    def fit(self, X, y=None):
        if self.site_col is None:
            if not isinstance(X, pd.DataFrame):
                raise TypeError("X must be a DataFrame with the covariate columns")
            _check_no_target(self.covariate_cols)
            self.feature_cols_ = [c for c in X.columns if c not in self.covariate_cols]
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            self.n_features_in_ = X.shape[1]
            self.cov_fill_ = X[list(self.covariate_cols)].median()
        else:
            site, _ = self._prepare_fit(X)
            self.sites_ = np.unique(site)
        D = self._design(X)
        Y = X[self.feature_cols_].to_numpy(dtype=float)
        self.coef_, *_ = np.linalg.lstsq(D, Y, rcond=None)
        return self

    def transform(self, X):
        Y = X[self.feature_cols_].to_numpy(dtype=float)
        return self._wrap(X, Y - self._design(X) @ self.coef_)
