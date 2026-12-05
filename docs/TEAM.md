# Team and ownership

| Member | Role | src modules | Notebook |
|---|---|---|---|
| A | Data, validation and analysis | config.py, data.py, metrics.py, cv.py, preprocessing.py, calibration.py, analysis.py, plots.py | notebooks/A_data_validation.ipynb, notebooks/00_eda.ipynb |
| B | ADHD target, class imbalance and ensemble | features_meta.py, imbalance.py, models_adhd.py, ensemble.py | notebooks/B_adhd_imbalance_ensemble.ipynb |
| C | Sex target and connectome features | connectome.py, selection.py, harmonize.py, models_sex.py | notebooks/C_sex_connectome.ipynb |

`run_all.ipynb` is shared: everyone adds their final steps to it.

## Rules
- **Every preprocessing step is an sklearn transformer fitted inside the fold.**
- Use the shared held-out split (20%, stratified on both labels, SEED = 42) and the same 5 CV folds (`src/cv.py`) for every model.
- Every experiment is one Table 1 row produced by the shared harness (`run_cv` in `src/cv.py`, or `results.save_row` for custom runners). It is stored as `results/rows/<exp_id>.json` plus `results/oof/<exp_id>.csv` (one file per experiment, so three people never edit the same file). `build_table1()` regenerates `outputs/table1.csv` and `results/all_rows.csv`; do not commit those two from experiment branches. `results/experiments_log.csv` is superseded by the row files.

## Experiment harness and hand-off contract

Full instructions and a template are in `experiments/README.md`. In short:

- **Features**: `src/features.py` loads the cached stateless blocks (`load_features(blocks)`), with every column prefixed `<block>__`. Train-dev children only; the held-out set needs `load_holdout(..., confirm_final_scoring=True)`.
- **Hand-off contract**: a person shares a model only as a **`ModelSpec` factory function committed on main** (`src/spec.py`): `ModelSpec(name, blocks, make, notes)`, where `make()` returns a fresh sklearn estimator or Pipeline that starts with `BlockSelector(blocks)`. Delivered functions: B `models_adhd.best_adhd_spec()`, `best_meta_sex_spec()`, `ensemble.final_specs(...)`; C `models_sex.best_sex_spec()`, `best_connectome_spec(target)`. Until delivered they raise `NotImplementedError`.
- **Fixed other-target model**: `reference.reference_meta_spec(target)` (LightGBM defaults on metadata). A person focusing on ADHD pairs their ADHD spec with `reference_meta_spec('sex')`, and vice versa, so rows differ only in the focus target.
- **Scripts**: `experiments/<P>/<EXPID>_<slug>.py`, run with `python -m experiments.<P>.<module>`. Variants use suffixes (`E13-pca100`).
- **Row conventions**: P0 rows use `threshold='fixed'` and no weights. From P1 on use `sample_weight='2x'` and `threshold='nested'` unless the experiment tests those choices.
- **Ownership**: each person edits only their own `src/` modules and `experiments/<P>/`. Shared files (`config`, `features`, `spec`, `reference`, `cv`, `metrics`, `results`) change only through Person A.
- **Figures**: personal ones in `outputs/figures/<P>/`, final ones in `outputs/figures/`.
- **Determinism**: seeds from `src/config.py`, `N_JOBS = 4` everywhere, LightGBM `deterministic=True`. Keep thread counts fixed across the three reproducibility runs.
