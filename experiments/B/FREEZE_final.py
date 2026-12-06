"""Step 4: freeze the final model (B phase 2).

    python -m experiments.B.FREEZE_final

1. run_final() once: saves results/rows/FINAL.json and results/oof/FINAL.csv; records the wall-clock seconds and the
   peak memory of that one full run (results/B_phase2_timing.json).
2. fit_final(): the model fitted on all train-dev children; thresholds tuned on the inner out-of-fold probabilities of
   all of them (single pass, no held-out data). Its thresholds go into the config.
3. outputs/figures/B/confusion_FINAL_adhd.png and confusion_FINAL_sex.png from the FINAL OOF predictions.
4. results/FINAL_CONFIG.json: members, parameters, threshold mode and values, switches, seeds, git commit hash.
The held-out children are never loaded.
"""
from __future__ import annotations

import json
import time

from src import ensemble, features, report_adhd, results
from src.config import FIG_DIR, INNER_SPLITS, N_FOLDS, N_JOBS, RESULTS_DIR, SEED

SWITCHES = dict(use_weights=True, threshold="nested", use_connectome=True, use_chain=True, use_ensemble=True)


def members(spec):
    return {"name": spec.name, "blocks": list(spec.blocks), "notes": spec.notes}


def main():
    t0 = time.time()
    out = ensemble.run_final(ensemble.FINAL_EXP_ID, **SWITCHES)
    timing = {"run_final_seconds": out["seconds"], "run_final_peak_mb": out["peak_mb"],
              "per_fold_seconds": [f["fit_seconds"] for f in out["folds"]]}
    print(f"FINAL  ADHD F1 {out['mean']['f1_adhd']:.3f} ± {out['sd']['f1_adhd']:.3f} | Sex F1 "
          f"{out['mean']['f1_sex']:.3f} ± {out['sd']['f1_sex']:.3f} | score {out['mean']['score']:.3f} ± "
          f"{out['sd']['score']:.3f}   {out['seconds']:.0f} s, peak {out['peak_mb']:.0f} MB", flush=True)

    model = ensemble.fit_final(**SWITCHES)
    spec_a, spec_s, chain, notes = ensemble._resolve(True, True, True, quiet=True)
    oof = out["oof"].set_index("participant_id")
    y_a, y_s = features.get_labels(oof.index)
    fig = FIG_DIR / "B"
    report_adhd.plot_confusion(y_a, oof["pred_adhd"], "FINAL: ADHD (out-of-fold)", fig / "confusion_FINAL_adhd.png",
                               class_names=("control", "ADHD"))
    report_adhd.plot_confusion(y_s, oof["pred_sex"], "FINAL: Sex_F (out-of-fold)", fig / "confusion_FINAL_sex.png",
                               class_names=("male", "female"))
    cfg = {
        "exp_id": ensemble.FINAL_EXP_ID, "choice": ensemble.FINAL_CHOICE,
        "adhd": {**members(spec_a), "chain": chain}, "sex": members(spec_s),
        "switches": SWITCHES, "sample_weight": "2x female-ADHD", "threshold_mode": "nested",
        "thresholds": {"per_fold_t_adhd": [f["t_adhd"] for f in out["folds"]],
                       "per_fold_t_sex": [f["t_sex"] for f in out["folds"]],
                       "fit_final_t_adhd": float(model.t_adhd_), "fit_final_t_sex": float(model.t_sex_),
                       "grid": "0.20..0.80 step 0.01, weighted F1, inner StratifiedKFold(%d, SEED) on the joint label"
                               % INNER_SPLITS},
        "seeds": {"SEED": SEED, "N_JOBS": N_JOBS, "inner_splits": INNER_SPLITS, "n_folds": N_FOLDS},
        "chain_calibration": "sigmoid (Platt) on inner out-of-fold P(female)",
        "notes": notes, "git": results.git_info(), "row": f"results/rows/{ensemble.FINAL_EXP_ID}.json",
        "oof": f"results/oof/{ensemble.FINAL_EXP_ID}.csv",
    }
    (RESULTS_DIR / "FINAL_CONFIG.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (RESULTS_DIR / "B_phase2_timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(f"fit_final thresholds: ADHD {model.t_adhd_:.2f}, Sex {model.t_sex_:.2f}; total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
