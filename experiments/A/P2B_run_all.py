"""Phase 2b driver (everything before the held-out set). Launch once, in the background:

    nohup env C_CACHE_DIR=/home/dokkaebi/prml_cache/c_cache python -m experiments.A.P2B_run_all \
        > /home/dokkaebi/prml_cache/logs/p2b_driver.log 2>&1 &

Runs each stage script in its own process (memory is returned between stages), in order, one at a time. A stage is
skipped if its output file exists, so a crash only costs the current stage and the driver can be started again.
Before every stage: stop if less than 6 GB are free on /. After stage 2 the driver stops if E31 says joint beats
nested by more than 1 SD. Wall time per stage -> results/A_phase2b_stage_times.csv. The held-out children are never
loaded by any stage.
"""
import json
import os
import subprocess
import sys
import time

from experiments.A import final_tools as ft

STAGES = [  # (name, module, output file that marks it done; None: always run)
    ("01_final_check", "P2B_01_final_check", "final_check.json"),
    ("02_e31", "P2B_02_e31_final", "e31.json"),
    ("03_ablation", "P2B_03_ablation", "ablation.csv"),
    ("04_learning_curve", "P2B_04_learning_curve", "learning_curve.csv"),
    ("05_permutation", "P2B_05_permutation", "permutation.csv"),
    ("06_repeated_cv", "P2B_06_repeated_cv", "repeated_cv.csv"),
    ("07_loso", "P2B_07_loso", "loso.csv"),
    ("08_site_columns", "P2B_08_site_columns", "nosite_loso.csv"),
    ("09_late_and_tests", "P2B_09_late_and_tests", None),
    ("10_figures", "P2B_10_figures", None),
]
CRITICAL = {"01_final_check", "02_e31"}
TIMES = ft.out("stage_times.csv")


def log_time(name, seconds, status):
    new = not TIMES.exists()
    with open(TIMES, "a") as f:
        if new:
            f.write("stage,seconds,status,finished\n")
        f.write(f"{name},{seconds:.1f},{status},{time.strftime('%Y-%m-%d %H:%M:%S')}\n")


def main():
    env = {**os.environ, "C_CACHE_DIR": os.environ.get("C_CACHE_DIR", ft.CACHE_DIR), "PYTHONUNBUFFERED": "1"}
    assert not env["C_CACHE_DIR"].startswith("/tmp")
    print(f"driver start {time.strftime('%Y-%m-%d %H:%M:%S')}; cache {env['C_CACHE_DIR']}", flush=True)
    for name, module, marker in STAGES:
        if marker is not None and ft.out(marker).exists():
            print(f"=== {name}: output exists, skipped", flush=True)
            continue
        print(f"=== {name}: free disk {ft.free_gb():.1f} GB", flush=True)
        if ft.free_gb() < ft.MIN_FREE_GB:
            print(f"STOP: less than {ft.MIN_FREE_GB} GB free before {name}", flush=True)
            sys.exit(2)
        t0 = time.time()
        rc = subprocess.run([sys.executable, "-m", f"experiments.A.{module}"], env=env).returncode
        dt = time.time() - t0
        log_time(name, dt, "ok" if rc == 0 else f"FAILED rc={rc}")
        print(f"=== {name}: {'done' if rc == 0 else 'FAILED rc=' + str(rc)} in {dt / 60:.1f} min", flush=True)
        if rc != 0 and name in CRITICAL:
            print("STOP: a critical stage failed", flush=True)
            sys.exit(1)
        if name == "02_e31" and json.loads(ft.out("e31.json").read_text())["stop"]:
            print("STOP: E31 verdict is STOP (joint beats nested by more than 1 SD); see results/A_phase2b_e31.json",
                  flush=True)
            sys.exit(3)
    print(f"driver finished {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()
