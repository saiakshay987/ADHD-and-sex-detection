"""Project package: WiDS Datathon 2025 ADHD and sex prediction (traditional ML only)."""
import os as _os

# joblib/loky counts physical cores with `wmic`, which newer Windows builds no longer ship;
# setting the count up front avoids a noisy (harmless) traceback.
_os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(_os.cpu_count() or 1))
