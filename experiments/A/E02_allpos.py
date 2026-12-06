"""E02-allpos: constant predictor, every child ADHD and female (P0: fixed thresholds, no weights)."""
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.cv import run_cv
from src.features import BlockSelector
from src.spec import ModelSpec

BLOCKS = ["meta_clean"]


def make():
    return Pipeline([("blocks", BlockSelector(BLOCKS)),
                     ("model", DummyClassifier(strategy="constant", constant=1))])


if __name__ == "__main__":
    adhd = ModelSpec("dummy-all-positive-adhd", BLOCKS, make, notes="constant positive")
    sex = ModelSpec("dummy-all-positive-sex", BLOCKS, make, notes="constant positive")
    run_cv("E02-allpos", "A", "Baseline: predict every child ADHD and female", adhd, sex, focus="both",
           sample_weight="none", threshold="fixed").summary()
