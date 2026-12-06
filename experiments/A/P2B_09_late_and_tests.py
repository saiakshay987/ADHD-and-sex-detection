"""Phase 2b stage 9: E21-late (late_fusion_spec, the E21 settings: 2x weights, nested thresholds, run_cv row), then
the E21 report and the key-claim tests (A8_key_tests) with Holm over every pair that ran.
The row is saved only if it does not exist; the tests and the report are always recomputed (cheap)."""
from experiments.A import final_tools as ft

STAGE = "09 E21-late and key tests"


def main():
    ft.setup()
    from experiments.A import A8_key_tests, E21_modality_ablation, E21_report
    from src import results
    if results.row_path("E21-late").exists():
        print(f"[{STAGE}] E21-late row exists, skipping the fit", flush=True)
    else:
        E21_modality_ablation.main(["E21-late"])
    E21_report.main()
    A8_key_tests.main()


if __name__ == "__main__":
    main()
