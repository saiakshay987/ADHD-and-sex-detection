"""Project package: WiDS Datathon 2025 ADHD and sex prediction (traditional ML only)."""
import os as _os

# joblib/loky counts physical cores with `wmic`, which newer Windows builds no longer ship;
# it then prints a long (harmless) traceback. Setting the counts up front avoids the call.
_os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(_os.cpu_count() or 1))
try:
    from joblib.externals.loky.backend import context as _loky_context
    if getattr(_loky_context, "physical_cores_cache", None) is None:
        _loky_context.physical_cores_cache = _os.cpu_count() or 1
except Exception:  # pragma: no cover - joblib layout differs between versions
    pass
