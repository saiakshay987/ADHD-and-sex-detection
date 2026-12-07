"""Table 1 (main rows), Table 2 and the write guard of run_all.ipynb, checked against the saved files only."""
import json

import pandas as pd
import pytest

from src import report_figures as RF
from src import results, run_all_helpers as H
from src.config import OUTPUT_DIR, RESULTS_DIR, ROOT_DIR


def test_main_rows_selection_and_columns(tmp_path):
    rows = results.load_rows()
    sel = RF.select_main_rows(rows)
    ids = [s["exp_id"] for s in sel]
    assert ids[0] == "E02-allpos" and ids[-1] == "FINAL" and len(ids) == len(set(ids)) == 13
    assert {"FINAL-noweights", "FINAL-fixedthr", "E21-meta", "E21-conn", "E21-early", "E24-full", "E25-full"} <= set(ids)
    t, _ = RF.build_table1_main(rows, tmp_path / "t.csv")
    full = results.build_table1(path=tmp_path / "t1.csv", all_rows_path=tmp_path / "all.csv")
    assert list(t.columns) == list(full.columns)
    assert t["Project score (mean of the two)"].str.fullmatch(r"\d\.\d{3} ± \d\.\d{3}").all()


def test_ablation_rows_match_saved_ablation_numbers():
    for exp_id, variant in (("FINAL-noweights", "no-weights"), ("FINAL-fixedthr", "fixed-threshold"), ("E21-meta", "no-connectome")):
        row = results.load_rows([exp_id])[0]
        ref = pd.read_csv(RESULTS_DIR / f"A_phase2b_ablation_{variant}.csv")
        assert row["mean"]["score"] == pytest.approx(ref["score"].mean(), abs=1e-9)
        assert row["mean"]["f1_sex"] == pytest.approx(ref["f1_sex"].mean(), abs=1e-9)
        assert not row["git"]["dirty"]


def test_table2_from_saved_predictions_equals_saved_table():
    pred = pd.read_csv(OUTPUT_DIR / "heldout_predictions.csv")
    cfg = json.loads((RESULTS_DIR / "FINAL_CONFIG.json").read_text())["thresholds"]
    t2 = H.table2_from_predictions(pred, cfg)
    assert H.compare_table2(t2, RESULTS_DIR / "A_table2.csv")["equal_to_3_decimals"]
    h = t2.iloc[0]
    assert (h["project_score"], h["acc_adhd"], h["acc_sex"]) == (0.808, 0.802, 0.786)
    assert [[h["adhd_tn"], h["adhd_fp"]], [h["adhd_fn"], h["adhd_tp"]]] == [[32, 44], [4, 163]]
    assert [[h["sex_tn"], h["sex_fp"]], [h["sex_fn"], h["sex_tp"]]] == [[133, 27], [25, 58]]


def test_write_guard_refuses_frozen_files():
    H.write_guard(ROOT_DIR, ["results/HOLDOUT_LOCK.txt", "outputs/heldout_predictions.csv"])
    try:
        for f in ("results/HOLDOUT_LOCK.txt", "outputs/heldout_predictions.csv"):
            with pytest.raises(PermissionError):
                H.assert_writable(ROOT_DIR / f)
        assert H.assert_writable(ROOT_DIR / "outputs" / "table2.csv")
    finally:
        H.write_guard(ROOT_DIR, [])
