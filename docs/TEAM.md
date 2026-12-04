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
- Log every experiment as one row in `results/experiments_log.csv`.
