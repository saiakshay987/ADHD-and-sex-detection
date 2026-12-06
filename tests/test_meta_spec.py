"""meta_spec: valid and invalid combinations, and fitting on a synthetic metadata frame."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

from src.data import (CATEGORICAL_COLS, EDU_LEVELS, OCC_LEVELS, QUANTITATIVE_COLS, VALID_CODES,
                      YEAR_COL)
from src.preprocessing import (META_ENCODE, META_IMPUTE, RECOMMENDED_META, meta_spec,
                               recommended_meta_spec)


def synth_meta(n=240, seed=0):
    rng = np.random.default_rng(seed)
    cols = {YEAR_COL: rng.choice([2016, 2017, 2018, 2019], n)}
    for c in CATEGORICAL_COLS[1:]:
        levels = VALID_CODES[c]
        v = rng.choice(levels, n).astype(float)
        v[rng.random(n) < 0.1] = np.nan
        cols[c] = v
    for c in QUANTITATIVE_COLS:
        v = rng.normal(10, 3, n)
        v[rng.random(n) < 0.15] = np.nan
        cols[c] = v
    df = pd.DataFrame(cols)
    df.columns = [f"meta_clean__{c}" for c in df.columns]
    df.index = [f"c{i}" for i in range(n)]
    y = (rng.random(n) < 0.5).astype(int)
    return df, y


@pytest.mark.parametrize("kwargs", [
    dict(model="lr", impute="native"), dict(model="lr", encode="native"),
    dict(model="lgbm", scale="standard"), dict(model="lgbm", scale="robust"),
    dict(model="svm"), dict(model="lr", impute="mean"), dict(model="lr", encode="hash"),
    dict(model="lr", scale="minmax")])
def test_invalid_combinations_raise(kwargs):
    with pytest.raises(ValueError):
        meta_spec("adhd", **kwargs)


def test_invalid_target_raises():
    with pytest.raises(ValueError):
        meta_spec("age", "lr")


def test_defaults_and_models():
    lr, gb = meta_spec("adhd", "lr"), meta_spec("sex", "lgbm")
    assert lr.name == "meta-lr-median-onehot-standard-adhd"
    assert gb.name == "meta-lgbm-native-native-none-sex"
    est_lr, est_gb = lr.fresh(), gb.fresh()
    assert isinstance(est_lr.steps[-1][1], LogisticRegression) and est_lr.steps[-1][1].max_iter == 5000
    assert isinstance(est_gb.steps[-1][1], LGBMClassifier)
    assert est_gb.steps[-1][1].get_params()["deterministic"] is True
    assert lr.fresh() is not lr.fresh()
    assert meta_spec("adhd", "lr", drop_site=True).name.endswith("-nosite-adhd")


def test_every_valid_combination_fits_and_predicts():
    X, y = synth_meta()
    n_valid = 0
    for model in ("lr", "lgbm"):
        for imp in META_IMPUTE:
            for enc in META_ENCODE:
                try:
                    spec = meta_spec("adhd", model, imp, enc)
                except ValueError:
                    continue
                n_valid += 1
                est = spec.fresh().fit(X.iloc[:160], y[:160])
                p = est.predict_proba(X.iloc[160:])[:, 1]
                assert np.isfinite(p).all(), spec.name
    assert n_valid == 5 * 4 + 6 * 5


def test_drop_site_removes_site_columns():
    X, y = synth_meta()
    est = meta_spec("adhd", "lgbm", drop_site=True).fresh().fit(X, y)
    names = list(est.named_steps["meta"].get_feature_names_out())
    assert not any(c in names for c in ("Basic_Demos_Study_Site", "MRI_Track_Scan_Location",
                                        "Basic_Demos_Enroll_Year"))
    est2 = meta_spec("adhd", "lgbm").fresh().fit(X, y)
    assert "Basic_Demos_Study_Site" in list(est2.named_steps["meta"].get_feature_names_out())


@pytest.mark.parametrize("model", ["lr", "lgbm"])
@pytest.mark.parametrize("encode", META_ENCODE)
def test_unseen_levels_do_not_crash(model, encode):
    """Study site 5 and a race code never seen in training must not break any encoder."""
    X, y = synth_meta()
    Xtr = X.copy()
    Xtr["meta_clean__PreInt_Demos_Fam_Child_Race"] = Xtr["meta_clean__PreInt_Demos_Fam_Child_Race"].clip(upper=8)
    Xte = X.iloc[:20].copy()
    Xte["meta_clean__Basic_Demos_Study_Site"] = 5.0
    Xte["meta_clean__PreInt_Demos_Fam_Child_Race"] = 11.0
    try:
        spec = meta_spec("adhd", model, None, encode)
    except ValueError:
        pytest.skip("invalid combination")
    est = spec.fresh().fit(Xtr, y)
    assert np.isfinite(est.predict_proba(Xte)[:, 1]).all()


def test_recommended_meta_spec_matches_dict():
    for model in ("lr", "lgbm"):
        rec = RECOMMENDED_META[model]
        spec = recommended_meta_spec("adhd", model, calibrate=False)
        assert spec.name == meta_spec("adhd", model, rec["impute"], rec["encode"], rec["scale"],
                                      rec["drop_site"]).name
    X, y = synth_meta()
    est = recommended_meta_spec("sex", "lr").fresh().fit(X, y)
    assert est.predict_proba(X)[:, 1].shape == (len(X),)


def test_recommended_lgbm_is_calibrated_and_fits():
    from sklearn.calibration import CalibratedClassifierCV
    X, y = synth_meta()
    spec = recommended_meta_spec("adhd", "lgbm")
    est = spec.fresh()
    assert isinstance(est.steps[-1][1], CalibratedClassifierCV)
    est.fit(X, y)
    assert np.isfinite(est.predict_proba(X)[:, 1]).all()
    assert not isinstance(recommended_meta_spec("adhd", "lgbm", calibrate=False).fresh().steps[-1][1],
                          CalibratedClassifierCV)
    with pytest.raises(ValueError):
        recommended_meta_spec("adhd", "svm")


@pytest.mark.parametrize("target,model", [("adhd", "lr"), ("sex", "lgbm")])
def test_recommended_meta_spec_drops_site_columns(target, model):
    assert RECOMMENDED_META[model]["drop_site"] is True
    X, y = synth_meta()
    spec = recommended_meta_spec(target, model, calibrate=False)
    assert "-nosite-" in spec.name
    est = spec.fresh().fit(X, y)
    names = list(est.named_steps["meta"].get_feature_names_out())
    for c in ("Basic_Demos_Study_Site", "MRI_Track_Scan_Location", "Basic_Demos_Enroll_Year"):
        assert not any(c in n for n in names), c
