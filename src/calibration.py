"""[A] Probability calibration helpers (technique H5)."""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from src.spec import ModelSpec

CALIBRATION_METHODS = ("none", "isotonic", "sigmoid")


def calibrate(estimator, method: str = "isotonic", cv=5, ensemble: bool = True) -> CalibratedClassifierCV:
    """H5 (FITTED). Wrap an estimator in CalibratedClassifierCV.

    method : 'isotonic' (flexible, needs a few hundred children per class) or 'sigmoid'
        (Platt scaling, safer for small folds).
    cv : internal CV used to fit the calibrator; it runs on the rows passed to fit() only, so
        within an outer fold the calibration never sees the validation rows. Pass an int or
        a CV splitter (stratified by default for classifiers).
    """
    if method not in ("isotonic", "sigmoid"):
        raise ValueError("method must be 'isotonic' or 'sigmoid'")
    return CalibratedClassifierCV(estimator, method=method, cv=cv, ensemble=ensemble)


def calibrated(spec: ModelSpec, method: str, cv: int = 3) -> ModelSpec:
    """ModelSpec whose FINAL model step is wrapped in CalibratedClassifierCV(method, cv=cv).

    The result is Pipeline([blocks, preprocessing..., ("model", CalibratedClassifierCV(final_model))]).
    Only the last step is wrapped: CalibratedClassifierCV forwards ``sample_weight`` to its base
    estimator only if that estimator's ``fit`` has a ``sample_weight`` argument, and a Pipeline does
    not, so wrapping a whole inner Pipeline would silently fit the model without the weights. With the
    last step wrapped, ``run_cv(sample_weight='2x')`` still weights the model fit and the calibrator.
    The preprocessing steps are fitted once on the training rows of the outer fold, as before; the
    calibrator's internal folds only re-fit the final model.

    method : 'none' returns ``spec`` unchanged; 'isotonic' or 'sigmoid' wrap the final step.
    """
    if method not in CALIBRATION_METHODS:
        raise ValueError(f"method must be one of {CALIBRATION_METHODS}, got {method!r}")
    if method == "none":
        return spec

    def make():
        est = spec.fresh()
        name, last = est.steps[-1]
        if last is None or isinstance(last, str):
            raise ValueError(f"spec '{spec.name}': the last Pipeline step must be an estimator")
        return Pipeline(list(est.steps[:-1]) + [(name, calibrate(last, method, cv=cv))])

    return ModelSpec(name=f"{spec.name}-cal-{method}", blocks=list(spec.blocks), make=make,
                     notes=f"{spec.notes}; final step wrapped in CalibratedClassifierCV({method}, cv={cv})")
