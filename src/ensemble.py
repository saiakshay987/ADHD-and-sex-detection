"""[B] Ensembling: voting, stacking, sex->ADHD chain and a 4-class model."""

# TODO:
#   - voting
#   - stacking
#   - sex_to_adhd_chain
#   - four_class_model


# --------------------------------------------------------------------------------------
# Hand-off stubs (Person A). Replace the bodies; keep the names and signatures.
# --------------------------------------------------------------------------------------
#: exp_id under which the final model's row and OOF file are saved.
FINAL_EXP_ID = "FINAL"


def final_specs(use_weights: bool = True, threshold: str = "nested", use_connectome: bool = True,
                use_chain: bool = True, use_ensemble: bool = True):
    """[B] The final (spec_adhd, spec_sex) pair, with the switches used for the ablation table."""
    raise NotImplementedError("B has not delivered this yet")
