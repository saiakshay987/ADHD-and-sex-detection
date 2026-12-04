"""[A] Global configuration: seed, paths and split/CV constants shared by every module."""
from pathlib import Path

SEED = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"   # gitignored cache of STATELESS features
OUTPUT_DIR = ROOT_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
EDA_FIG_DIR = FIG_DIR / "eda"
RESULTS_DIR = ROOT_DIR / "results"

HOLDOUT_IDS_PATH = OUTPUT_DIR / "holdout_ids.csv"
FOLDS_PATH = RESULTS_DIR / "folds.csv"

N_FOLDS = 5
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
