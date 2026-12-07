# ADHD and sex prediction from metadata and fMRI connectomes (WiDS Datathon 2025, PRML course project)
Run: `pip install -r requirements.txt`, put the Kaggle files in `data/raw/`, then run `run_all.ipynb` (`jupyter nbconvert --to notebook --execute run_all.ipynb --output run_all_executed.ipynb`).
Seed `SEED = 42` (`src/config.py`), `N_JOBS = 4`, Python 3.13; about 40 s with a warm tangent-space cache; about 6 min from a fresh clone (measured on 4 cores: cold tangent-space cache plus building `data/processed/`); about 3 min more if `RERUN_TABLE1 = True`.
Outputs appear in `outputs/`: `table1.csv`, `run_log.txt`, and in `outputs/run_all/` the Kaggle `submission.csv`, the held-out `table2.csv`, predictions and figures.
Longer notes (experiments, preprocessing, determinism, held-out rules): `docs/README_DETAILS.md`.
