"""calibration.calibrated wraps only the final step, so sample_weight reaches the fitted model."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.calibration import calibrated
from src.cv import _weight_params
from src.features import BlockSelector
from src.spec import ModelSpec


def _data(n=300, seed=1):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=[f"meta_clean__m{i}" for i in range(4)])
    y = (X["meta_clean__m0"] + rng.normal(scale=1.0, size=n) > 0).astype(int).to_numpy()
    w = np.where((y == 1) & (X["meta_clean__m1"] > 0), 8.0, 1.0)
    return X, y, w


def _spec():
    def make():
        return Pipeline([("blocks", BlockSelector(["meta_clean"])), ("scale", StandardScaler()),
                         ("model", LogisticRegression(max_iter=2000))])
    return ModelSpec("lr-test", ["meta_clean"], make)


def _inner_coef(est):
    cal = est.steps[-1][1]
    return np.mean([c.estimator.coef_ for c in cal.calibrated_classifiers_], axis=0)


def test_none_returns_spec_unchanged():
    spec = _spec()
    assert calibrated(spec, "none") is spec


def test_bad_method_raises():
    with pytest.raises(ValueError):
        calibrated(_spec(), "platt")


@pytest.mark.parametrize("method", ["isotonic", "sigmoid"])
def test_final_step_wrapped_and_contract_kept(method):
    spec = calibrated(_spec(), method)
    spec.check()
    est = spec.fresh()
    assert isinstance(est.steps[0][1], BlockSelector)
    assert isinstance(est.steps[-1][1], CalibratedClassifierCV)
    assert isinstance(est.steps[-1][1].estimator, LogisticRegression)   # NOT a Pipeline
    assert est.steps[-1][1].cv == 3 and est.steps[-1][1].method == method


@pytest.mark.parametrize("method", ["isotonic", "sigmoid"])
def test_sample_weight_changes_the_fitted_inner_model(method):
    X, y, w = _data()
    spec = calibrated(_spec(), method)
    est_w, est_u = spec.fresh(), spec.fresh()
    est_w.fit(X, y, **_weight_params(est_w, w))
    est_u.fit(X, y)
    assert not np.allclose(_inner_coef(est_w), _inner_coef(est_u))
    assert not np.allclose(est_w.predict_proba(X), est_u.predict_proba(X))


def test_wrapping_a_whole_pipeline_would_drop_the_weights():
    """Negative control: this is the pitfall calibrated() avoids."""
    X, y, w = _data()
    inner = _spec().fresh()
    wrong = CalibratedClassifierCV(inner, method="sigmoid", cv=3)
    wrong_w = CalibratedClassifierCV(_spec().fresh(), method="sigmoid", cv=3)
    wrong.fit(X, y)
    wrong_w.fit(X, y, sample_weight=w)
    p1, p2 = wrong.predict_proba(X), wrong_w.predict_proba(X)
    # the model fits are identical (weights silently ignored); only the calibrator saw the weights
    c1 = np.mean([c.estimator.steps[-1][1].coef_ for c in wrong.calibrated_classifiers_], axis=0)
    c2 = np.mean([c.estimator.steps[-1][1].coef_ for c in wrong_w.calibrated_classifiers_], axis=0)
    assert np.allclose(c1, c2)
    assert p1.shape == p2.shape
