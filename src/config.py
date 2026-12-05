"""[A] Global configuration: seed, paths and split/CV constants shared by every module."""
from pathlib import Path

SEED = 42

# Determinism: every model uses SEED for random_state and N_JOBS threads. Thread counts change the
# floating-point summation order in some estimators (LightGBM histograms, KMeans, BLAS), so
# N_JOBS must stay fixed, and so must OMP_NUM_THREADS / MKL_NUM_THREADS / OPENBLAS_NUM_THREADS
# if you set them, for all three reproducibility runs. Never use n_jobs=-1 in model code.
N_JOBS = 4

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"   # gitignored cache of STATELESS features
OUTPUT_DIR = ROOT_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
EDA_FIG_DIR = FIG_DIR / "eda"
RESULTS_DIR = ROOT_DIR / "results"

ROWS_DIR = RESULTS_DIR / "rows"           # one JSON per experiment (Table 1 row + per-fold metrics)
OOF_DIR = RESULTS_DIR / "oof"             # one CSV per experiment (out-of-fold probabilities)
ALL_ROWS_PATH = RESULTS_DIR / "all_rows.csv"
TABLE1_PATH = OUTPUT_DIR / "table1.csv"

HOLDOUT_IDS_PATH = OUTPUT_DIR / "holdout_ids.csv"
FOLDS_PATH = RESULTS_DIR / "folds.csv"

N_FOLDS = 5
INNER_SPLITS = 4          # inner StratifiedKFold used to tune thresholds inside each outer fold
HOLDOUT_FRAC = 0.2

ID_COL = "participant_id"
TARGET_ADHD = "ADHD_Outcome"
TARGET_SEX = "Sex_F"
TARGETS = [TARGET_ADHD, TARGET_SEX]

# Raw file names per (split, version). Paths are relative to DATA_DIR.
RAW_FILES = {
    ("train", "new"): {
        "categorical": Path("TRAIN_NEW") / "TRAIN_CATEGORICAL_METADATA_new.xlsx",
        "quantitative": Path("TRAIN_NEW") / "TRAIN_QUANTITATIVE_METADATA_new.xlsx",
        "connectome": Path("TRAIN_NEW") / "TRAIN_FUNCTIONAL_CONNECTOME_MATRICES_new_36P_Pearson.csv",
        "labels": Path("TRAIN_NEW") / "TRAINING_SOLUTIONS.xlsx",
    },
    ("train", "old"): {
        "categorical": Path("TRAIN_OLD") / "TRAIN_CATEGORICAL_METADATA.xlsx",
        "quantitative": Path("TRAIN_OLD") / "TRAIN_QUANTITATIVE_METADATA.xlsx",
        "connectome": Path("TRAIN_OLD") / "TRAIN_FUNCTIONAL_CONNECTOME_MATRICES.csv",
        "labels": Path("TRAIN_OLD") / "TRAINING_SOLUTIONS.xlsx",
    },
    ("test", "new"): {
        "categorical": Path("TEST") / "TEST_CATEGORICAL.xlsx",
        "quantitative": Path("TEST") / "TEST_QUANTITATIVE_METADATA.xlsx",
        "connectome": Path("TEST") / "TEST_FUNCTIONAL_CONNECTOME_MATRICES.csv",
    },
}
DATA_DICTIONARY_PATH = DATA_DIR / "Data Dictionary.xlsx"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "SAMPLE_SUBMISSION.xlsx"
