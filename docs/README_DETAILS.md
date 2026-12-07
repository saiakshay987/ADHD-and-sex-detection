# Project notes (moved from the README)

Longer notes of the former README. The README itself is the short version.

## ADHD-and-sex-detection
PRML course Project

## How to run
1. `pip install -r requirements.txt`
2. Put the Kaggle files in `data/raw/` (see `../data/README.md`).
3. Open `run_all.ipynb` and run all cells top to bottom.
4. Outputs (table1.csv, table1_main.csv, table2.csv, submission.csv, figures/, run_log.txt) appear in `outputs/`; scratch files (holdout_ids.csv, predictions, extra figures) in `outputs/run_all/`.

Seed: `SEED = 42` (set in `src/config.py`).

## Data preparation
- `python -m src.build_features` caches every stateless feature set in `data/processed/` (about 2 minutes).
- `python -m pytest` runs the metric, connectome, split and fold-safety tests.
- `notebooks/00_eda.ipynb` is the EDA (report: `docs/EDA_REPORT.md`). `notebooks/01_preprocessing.ipynb` demonstrates every preprocessing technique on fold 0 (catalogue: `docs/PREPROCESSING.md`).
- Held-out IDs: `outputs/holdout_ids.csv`. Shared CV folds: `results/folds.csv`.

## Experiments
- Every experiment is one script in `experiments/<P>/` that calls `run_cv` (`src/cv.py`); rules, template and the `ModelSpec` hand-off contract are in `experiments/README.md`.
- Rows are saved as `results/rows/<exp_id>.json` and `results/oof/<exp_id>.csv`; `python -c "from src.results import build_table1; build_table1()"` writes `outputs/table1.csv` and `results/all_rows.csv`.
- Determinism: `SEED = 42` and `N_JOBS = 4` (`src/config.py`); keep thread counts fixed across the three reproducibility runs. Python 3.13, `pandas<3`.
