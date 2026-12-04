# ADHD-and-sex-detection
PRML course Project

## How to run
1. `pip install -r requirements.txt`
2. Put the Kaggle files in `data/raw/` (see `data/README.md`).
3. Open `run_all.ipynb` and run all cells top to bottom.
4. Outputs (submission.csv, table1.csv, holdout_ids.csv, run_log.txt) appear in `outputs/`.

Seed: `SEED = 42` (set in `src/config.py`).

## Data preparation
- `python -m src.build_features` caches every stateless feature set in `data/processed/` (about 2 minutes).
- `python -m pytest` runs the metric, connectome, split and fold-safety tests.
- `notebooks/00_eda.ipynb` is the EDA (report: `docs/EDA_REPORT.md`). `notebooks/01_preprocessing.ipynb` demonstrates every preprocessing technique on fold 0 (catalogue: `docs/PREPROCESSING.md`).
- Held-out IDs: `outputs/holdout_ids.csv`. Shared CV folds: `results/folds.csv`.
