"""[A] Probability calibration helper (technique H5)."""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV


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
