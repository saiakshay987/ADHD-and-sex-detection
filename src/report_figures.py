"""[A] The curated Table 1 (outputs/table1_main.csv) and the three mandatory report figures with their caption files.

Everything here reads saved rows (results/rows) or the CSV files built from them; nothing is fitted and no held-out child
is loaded. Figures follow the style of src/plots.py (one categorical palette, thin marks, recessive grid, labelled axes).
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import results  # noqa: E402
from src.plots import GRID, INK, INK2, SERIES, SURFACE, _style  # noqa: E402

#: The three one-at-a-time ablations of FINAL. The no-connectome variant is identical, fold by fold, to the existing row E21-meta
#: (experiments/A/P3_01_ablation_rows.py checks it), so that row is reused instead of a duplicate.
ABLATION_IDS = ["FINAL-noweights", "FINAL-fixedthr", "E21-meta"]
HIGHLIGHT, OTHER, REFERENCE = SERIES[0], "#8f8e89", INK2


# ------------------------------------------------------------------------------------------------------------------
# Table 1 (main rows): the rows are chosen by rules stated here and printed by the notebook
# ------------------------------------------------------------------------------------------------------------------
def _by_id(rows):
    return {r["exp_id"]: r for r in rows}


def select_main_rows(rows: list[dict]) -> list[dict]:
    """The curated rows of outputs/table1_main.csv, in table order, each with the rule that chose it.

    Returns dicts {exp_id, name, rule, candidates}. The Phase 1 picks are computed from ``rows`` (the saved rows of Table 1)
    with the rules below, so a different set of rows would give a different pick; the fixed rows are named in the code.
    """
    by = _by_id(rows)

    def startswith(prefix, owner=None):
        return [r for r in rows if r["description"].startswith(prefix) and (owner is None or r["owner"] == owner)]

    def best(cands, key):
        cands = sorted(cands, key=lambda r: -r["mean"][key])
        return cands[0], cands

    linear = [by["E03"]] + startswith("Logistic regression, metadata", "A")
    lgbm = [by["E04"]] + startswith("LightGBM, metadata", "A")
    # metadata-only ADHD models of Phase 1: B's model zoo and tuned rows, A's preprocessing rows (single models, no ensembles)
    meta_adhd = [r for r in rows if r["owner"] in ("A", "B") and r["exp_id"] not in ("E02", "E02-allpos")
                 and re.match(r"^(E0[3-4]|E1[0-8]|E2[2-3]|E29|E31|PP[BCDGH])", r["exp_id"]) and r["specs"].get("adhd")
                 and r["focus"] in ("both", "adhd") and "connectome" not in r["description"].lower()
                 and "edges" not in r["description"].lower()]
    # connectome Sex models of Phase 1: C's rows that predict Sex_F from connectome features (alone or with metadata)
    # (C's Phase 1 = E12-E16, E26, E27, E41, E43, PP* and CONN-* rows; the E20 late-fusion rows, the E50-E54 stretch rows and the
    #  C-best refresh are Phase 2 and later)
    conn_sex = [r for r in rows if r["owner"] == "C" and r["focus"] == "sex"
                and re.match(r"^(E1[2-6]|E2[67]|E4[13]|PP|CONN-)", r["exp_id"])]
    out = []
    pick, c = best(linear, "score")
    out.append(dict(exp_id=pick["exp_id"], name="Best linear baseline (logistic regression, metadata)", candidates=c,
                    rule="highest mean project score among the Phase 1 logistic-regression-on-metadata rows (E03 and A's "
                         "E17/E18/E29/E31/PPB/PPC/PPG rows)"))
    pick, c = best(lgbm, "score")
    out.append(dict(exp_id=pick["exp_id"], name="Best LightGBM baseline (metadata)", candidates=c,
                    rule="highest mean project score among the Phase 1 LightGBM-on-metadata rows (E04 and A's E17/E18/E29/PPB/PPC rows)"))
    pick, c = best(meta_adhd, "f1_adhd")
    out.append(dict(exp_id=pick["exp_id"], name="Best metadata ADHD model (Phase 1)", candidates=c,
                    rule="highest mean ADHD F1 among the Phase 1 metadata-only single models (A and B rows E03-E31, PPB/PPC/PPD/PPG/PPH)"))
    pick, c = best(conn_sex, "f1_sex")
    out.append(dict(exp_id=pick["exp_id"], name="Best connectome Sex model (Phase 1)", candidates=c,
                    rule="highest mean Sex F1 among C's Phase 1 Sex rows built on connectome features (E12-E16, E26, E27, E41, E43, PP*, CONN-*; C's own hand-off, "
                         "src/models_sex.BEST_SEX_EXP_ID)"))
    fixed = [
        ("E02-allpos", "All-positive baseline (every child ADHD and female)", "fixed: the constant predictor every model has to beat"),
        ("E21-meta", "Metadata only = FINAL without connectome", "fixed: E21 ablation, ADHD and Sex from metadata; identical to the use_connectome=False ablation of FINAL, so it is the no-connectome row"),
        ("E21-conn", "Connectome only (E21 modality ablation)", "fixed: E21 ablation, both targets from the connectome"),
        ("E21-early", "Metadata + connectome, early fusion (E21)", "fixed: E21 ablation, the final model's structure in the E21 harness"),
        ("FINAL-noweights", "FINAL without 2x sample weights", "fixed: ablation of FINAL, use_weights=False"),
        ("FINAL-fixedthr", "FINAL with fixed 0.5 thresholds", "fixed: ablation of FINAL, threshold='fixed'"),
        ("E24-full", "Soft-voting ensemble", "fixed: B's ensemble, kept to show that it does not beat FINAL"),
        ("E25-full", "Stacking ensemble", "fixed: B's ensemble, kept to show that it does not beat FINAL"),
        ("FINAL", "FINAL model (ExtraTrees ADHD, tangent-space LR Sex)", "fixed: the frozen final model"),
    ]
    byid = {r["exp_id"]: r for r in rows}
    for exp_id, name, rule in fixed:
        out.append(dict(exp_id=exp_id, name=name, rule=rule, candidates=[byid[exp_id]]))
    # table order: baseline, Phase 1 picks, E21, ablations, ensembles, FINAL
    order = ["E02-allpos", out[0]["exp_id"], out[1]["exp_id"], out[2]["exp_id"], out[3]["exp_id"], "E21-meta", "E21-conn",
             "E21-early", "FINAL-noweights", "FINAL-fixedthr", "E24-full", "E25-full", "FINAL"]
    by_out = {o["exp_id"]: o for o in out}
    assert len(by_out) == len(out) == len(order), "a Phase 1 pick coincides with a fixed row"
    return [by_out[i] for i in order]


def build_table1_main(rows: list[dict], path) -> tuple[pd.DataFrame, list[dict]]:
    """Write outputs/table1_main.csv: the columns of table1.csv, one curated row each (mean +/- SD to 3 decimals)."""
    sel = select_main_rows(rows)
    by = _by_id(rows)
    recs = []
    for s in sel:
        r = by[s["exp_id"]]
        recs.append({"Model": f"{s['name']} ({r['exp_id']})",
                     "ADHD F1 (weighted)": results._pm(r, "f1_adhd"), "Sex F1 (weighted)": results._pm(r, "f1_sex"),
                     "Project score (mean of the two)": results._pm(r, "score"),
                     "ADHD accuracy": f"{r['mean']['acc_adhd']:.3f}", "Sex accuracy": f"{r['mean']['acc_sex']:.3f}"})
    df = pd.DataFrame(recs, columns=["Model", "ADHD F1 (weighted)", "Sex F1 (weighted)", "Project score (mean of the two)",
                                     "ADHD accuracy", "Sex accuracy"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df, sel


def _pm_parse(s: str) -> tuple[float, float]:
    m, sd = s.split("±")
    return float(m), float(sd)


# ------------------------------------------------------------------------------------------------------------------
# figures
# ------------------------------------------------------------------------------------------------------------------
def _caption(fig_path: Path, text: str) -> None:
    fig_path.with_suffix(".txt").write_text(text.strip() + "\n")


def fig_project_scores(table1_main_path, fig_path, baseline_label_id="E02-allpos") -> str:
    """(a) Project score of the rows of table1_main.csv, mean +/- SD over the 5 folds, FINAL highlighted (horizontal bars)."""
    t = pd.read_csv(table1_main_path)
    mean, sd = zip(*(_pm_parse(s) for s in t["Project score (mean of the two)"]))
    mean, sd = np.array(mean), np.array(sd)
    labels = list(t["Model"])
    final = [i for i, m in enumerate(labels) if m.endswith("(FINAL)")]
    assert len(final) == 1
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(t) + 1.4), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    y = np.arange(len(t))[::-1]
    ax.barh(y, mean, height=0.62, color=[HIGHLIGHT if i == final[0] else OTHER for i in range(len(t))], zorder=2)
    ax.errorbar(mean, y, xerr=sd, fmt="none", ecolor=INK, elinewidth=1.0, capsize=3, zorder=3)
    for yi, m, s in zip(y, mean, sd):
        ax.text(m + s + 0.006, yi, f"{m:.3f}", va="center", ha="left", fontsize=8, color=INK2)
    ax.axvline(mean[labels.index(next(l for l in labels if f"({baseline_label_id})" in l))], color=REFERENCE, linestyle=":",
               linewidth=1.0, zorder=1)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlabel("Project score (5-fold mean, error bar = 1 SD; axis from 0.60)", color=INK2, fontsize=9)
    ax.set_ylabel("Model (row id)", color=INK2, fontsize=9)
    ax.set_xlim(0.6, min(1.0, float(np.max(mean + sd)) + 0.07))
    fig.tight_layout()
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    others = [i for i in range(len(t)) if i != final[0]]
    top = max(others, key=lambda i: mean[i])
    within = mean[top] - mean[final[0]] <= sd[final[0]]
    cap = (f"The final model reaches a cross-validated project score of {mean[final[0]]:.3f} against {mean[0]:.3f} for predicting every child "
           f"ADHD and female (dotted line), and the best other row ({labels[top].rsplit('(', 1)[1].rstrip(')')}, {mean[top]:.3f}) is "
           + ("within one fold SD of it." if within else "more than one fold SD above it."))
    _caption(fig_path, cap)
    return cap


def fig_heldout_confusion(pred: pd.DataFrame, fig_path) -> tuple[str, np.ndarray, np.ndarray]:
    """(b) Confusion matrices of the final model on the held-out children, ADHD and Sex_F side by side, counts and row shares."""
    from sklearn.metrics import confusion_matrix
    cms = {}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), facecolor=SURFACE, layout="constrained")
    for ax, (target, yt, yp, names, title) in zip(axes, [
            ("ADHD", "y_adhd", "pred_adhd", ("no ADHD", "ADHD"), "ADHD_Outcome"),
            ("Sex", "y_sex", "pred_sex", ("male", "female"), "Sex_F")]):
        cm = confusion_matrix(pred[yt].astype(int), pred[yp].astype(int), labels=[0, 1])
        cms[target] = cm
        share = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({100 * share[i, j]:.0f}% of row)", ha="center", va="center", fontsize=10,
                        color="white" if share[i, j] > 0.55 else INK)
        ax.set_xticks([0, 1], labels=list(names), fontsize=9)
        ax.set_yticks([0, 1], labels=list(names), fontsize=9)
        ax.set_xlabel("Predicted label", color=INK2, fontsize=9)
        ax.set_ylabel("True label", color=INK2, fontsize=9)
        ax.set_title(f"{title}, held-out ({len(pred)} children)", fontsize=10, color=INK)
    fig.colorbar(im, ax=list(axes), fraction=0.04, pad=0.03, label="share of true class")
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    a, s = cms["ADHD"], cms["Sex"]
    cap = (f"On the {len(pred)} held-out children the final model finds {a[1, 1]} of {a[1].sum()} ADHD children and {s[1, 1]} of "
           f"{s[1].sum()} girls, but it labels {s[0, 1]} of {s[0].sum()} boys as female and {a[0, 1]} of {a[0].sum()} children without ADHD as ADHD "
           f"(rows true class, columns prediction).")
    _caption(fig_path, cap)
    return cap, a, s


def fig_ablation(rows: list[dict], fig_path) -> str:
    """(c) Project score of FINAL and the three one-at-a-time ablations (mean +/- SD over 5 folds), one bar each."""
    by = _by_id(rows)
    ids = ["FINAL", *ABLATION_IDS]
    names = {"FINAL": "FINAL", "FINAL-noweights": "no 2x weights", "FINAL-fixedthr": "fixed 0.5 thresholds",
             "E21-meta": "no connectome"}
    mean = np.array([by[i]["mean"]["score"] for i in ids])
    sd = np.array([by[i]["sd"]["score"] for i in ids])
    base = by["E02-allpos"]["mean"]["score"]
    fig, ax = plt.subplots(figsize=(6.6, 4.2), facecolor=SURFACE)
    _style(ax)
    x = np.arange(len(ids))
    ax.bar(x, mean, width=0.6, color=[HIGHLIGHT if i == "FINAL" else OTHER for i in ids], zorder=2)
    ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK, elinewidth=1.0, capsize=3, zorder=3)
    for xi, m, s in zip(x, mean, sd):
        ax.text(xi, m + s + 0.006, f"{m:.3f}", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.axhline(base, color=REFERENCE, linestyle=":", linewidth=1.0, zorder=1, label=f"all-positive baseline (E02-allpos) {base:.3f}")
    ax.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=INK2)
    ax.set_xticks(x, [f"{names[i]}\n({i})" for i in ids], fontsize=8)
    ax.set_xlabel("Variant of the final model (one component removed at a time)", color=INK2, fontsize=9)
    ax.set_ylabel("Project score\n(5-fold mean, error bar = 1 SD; axis from 0.60)", color=INK2, fontsize=9)
    ax.set_ylim(0.6, min(1.0, float(np.max(mean + sd)) + 0.06))
    fig.tight_layout()
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    drop = dict(zip(ids, mean[0] - mean))
    small = abs(drop["FINAL-noweights"]) <= sd[0]
    cap = (f"The tuned thresholds and the connectome carry the final model's cross-validated score of {mean[0]:.3f} (fixed 0.5 thresholds lose "
           f"{drop['FINAL-fixedthr']:.3f}, removing the connectome loses {drop['E21-meta']:.3f}), whereas removing the 2x sample weights changes it by "
           f"{'only ' if small else ''}{abs(drop['FINAL-noweights']):.3f}" + (", less than one fold SD." if small else "."))
    _caption(fig_path, cap)
    return cap
