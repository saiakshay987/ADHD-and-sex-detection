"""[B] Builders for the ADHD classifiers."""

# TODO:
#   - build_adhd_models()


# --------------------------------------------------------------------------------------
# Hand-off stubs (Person A). Replace the bodies; keep the names and signatures.
# Each returns a src.spec.ModelSpec (see docs/TEAM.md).
# --------------------------------------------------------------------------------------
from src.spec import ModelSpec  # noqa: E402


def best_adhd_spec() -> ModelSpec:
    """[B] The best ADHD model on its best feature set, as a ModelSpec."""
    raise NotImplementedError("B has not delivered this yet")


def best_meta_sex_spec() -> ModelSpec:
    """[B] The best metadata-only Sex_F model, as a ModelSpec."""
    raise NotImplementedError("B has not delivered this yet")
