"""[A] Global configuration: seed, paths and split/CV constants shared by every module."""
from pathlib import Path

SEED = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_DIR = ROOT_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"

N_FOLDS = 5
HOLDOUT_FRAC = 0.2
