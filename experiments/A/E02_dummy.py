"""E02: DummyClassifier(most_frequent) on metadata, both targets (P0: fixed thresholds, no weights)."""
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.cv import run_cv
from src.features import BlockSelector
from src.spec import ModelSpec

BLOCKS = ["meta_clean"]


def make():
    return Pipeline([("blocks", BlockSelector(BLOCKS)),
                     ("model", DummyClassifier(strategy="most_frequent"))])


if __name__ == "__main__":
    adhd = ModelSpec("dummy-most-frequent-adhd", BLOCKS, make, notes="most frequent class")
    sex = ModelSpec("dummy-most-frequent-sex", BLOCKS, make, notes="most frequent class")
    run_cv("E02", "A", "Dummy: most frequent class, metadata", adhd, sex, focus="both",
           sample_weight="none", threshold="fixed").summary()
