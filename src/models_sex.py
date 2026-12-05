"""[C] Builders for the sex classifiers."""

# TODO:
#   - build_sex_models()


# --------------------------------------------------------------------------------------
# Hand-off stubs (Person A). Replace the bodies; keep the names and signatures.
# Each returns a src.spec.ModelSpec (see docs/TEAM.md).
# --------------------------------------------------------------------------------------
from src.spec import ModelSpec  # noqa: E402


def best_sex_spec() -> ModelSpec:
    """[C] The best Sex_F model (metadata and/or connectome), as a ModelSpec."""
    raise NotImplementedError("C has not delivered this yet")


def best_connectome_spec(target: str) -> ModelSpec:
    """[C] The best connectome-based model for ``target`` ('adhd' or 'sex'), as a ModelSpec."""
    raise NotImplementedError("C has not delivered this yet")
