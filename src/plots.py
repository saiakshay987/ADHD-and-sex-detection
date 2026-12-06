"""[A] Figures: project-score bars, per-fold scores, calibration curves, the learning curve and the ablation bars.

All figures are matplotlib PNGs with one restrained palette (the reference categorical order),
thin marks, a recessive grid and labelled axes. Each function saves to ``path`` when given and
returns what is documented (a caption string for ``plot_project_scores``, the figure otherwise).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402

from src import results  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, path):
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")


def _rows(exp_ids):
    return results.load_rows(None if exp_ids is None else list(exp_ids))


def plot_project_scores(exp_ids: Sequence[str] | None = None, path=None) -> str:
    """Bar chart of the project score (mean over folds) with +/- 1 SD error bars, one bar per row.

    exp_ids : rows to show, in this order (None: every saved row). path : PNG to write.
    Returns the caption text for the figure.
    """
    rows = _rows(exp_ids)
    if not rows:
        raise ValueError("no rows to plot")
    mean = np.array([r["mean"]["score"] for r in rows])
    sd = np.array([r["sd"]["score"] for r in rows])
    labels = [r["exp_id"] for r in rows]
    fig, ax = plt.subplots(figsize=(max(5.0, 0.55 * len(rows) + 2), 4.0), facecolor=SURFACE)
    _style(ax)
    x = np.arange(len(rows))
    ax.bar(x, mean, width=0.6, color=SERIES[0], zorder=2)
    ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK, elinewidth=1.0, capsize=3, zorder=3)
    ax.set_xticks(x, labels, rotation=60 if len(rows) > 6 else 0, ha="right" if len(rows) > 6 else "center")
    ax.set_xlabel("Experiment (row id)", color=INK2, fontsize=9)
    ax.set_ylabel("Project score (mean weighted F1)", color=INK2, fontsize=9)
    ax.set_ylim(0, min(1.0, float(np.max(mean + sd)) * 1.15 + 0.02))
    _save(fig, path)
    plt.close(fig)
    best = rows[int(np.argmax(mean))]["exp_id"]
    return (f"Project score of {len(rows)} experiments, mean over the 5 shared cross-validation folds of "
            f"the training-development children (bars) with +/- 1 SD over folds (error bars). The score "
            f"is the mean of the weighted F1 for ADHD and for Sex_F (female-ADHD children weigh 2). "
            f"Highest mean: {best} ({mean.max():.3f}).")


def plot_per_fold(exp_ids: Sequence[str] | None = None, path=None):
    """Project score of every row in each of the 5 folds (one line per row). Returns the figure."""
    rows = _rows(exp_ids)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    _style(ax)
    for i, r in enumerate(rows):
        f = pd.DataFrame(r["folds"]).sort_values("fold")
        ax.plot(f["fold"], f["score"], marker="o", markersize=4, linewidth=1.2,
                color=SERIES[i % len(SERIES)], label=r["exp_id"])
    ax.set_xticks(range(5))
    ax.set_xlabel("Cross-validation fold", color=INK2, fontsize=9)
    ax.set_ylabel("Project score", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=7, labelcolor=INK2, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _save(fig, path)
    return fig


def plot_calibration_curves(exp_ids: Sequence[str], path=None, n_bins: int = 8):
    """Reliability curves (quantile bins) of the out-of-fold probabilities, ADHD left, Sex_F right.

    Labels come from the train-dev children only (features.get_labels refuses the held-out set).
    The legend gives each row's Brier score. Returns the figure.
    """
    from src import features
    rows = _rows(exp_ids)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), facecolor=SURFACE)
    for ax, tgt, col in zip(axes, ("ADHD", "Sex_F"), ("adhd", "sex")):
        _style(ax)
        ax.plot([0, 1], [0, 1], color=INK2, linewidth=0.8, linestyle="--", label="perfect")
        for i, r in enumerate(rows):
            oof = results.load_oof(r["exp_id"])
            y = features.get_labels(oof.index)[0 if col == "adhd" else 1].to_numpy()
            p = oof[f"p_{col}"].to_numpy()
            frac, mp = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
            ax.plot(mp, frac, marker="o", markersize=4, linewidth=1.2, color=SERIES[i % len(SERIES)],
                    label=f"{r['exp_id']} (Brier {r['mean']['brier_' + col]:.3f})")
        ax.set_title(tgt, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Mean predicted probability", color=INK2, fontsize=9)
        ax.set_ylabel("Observed fraction positive", color=INK2, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=6.5, labelcolor=INK2, loc="upper left")
    _save(fig, path)
    return fig


def plot_learning_curve(curve: pd.DataFrame, path=None):
    """Project score against training size. ``curve`` has columns n_train, frac, score_mean, score_sd,
    f1_adhd_mean, f1_sex_mean (from analysis.learning_curve_project). Returns the figure."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2), facecolor=SURFACE)
    _style(ax)
    x = curve["n_train"].to_numpy()
    for j, (col, lab) in enumerate((("f1_adhd_mean", "ADHD F1"), ("f1_sex_mean", "Sex_F F1"))):
        ax.plot(x, curve[col], color=SERIES[1 + j], linewidth=1.0, marker="o", markersize=3.5, label=lab)
    m, s = curve["score_mean"].to_numpy(), curve["score_sd"].to_numpy()
    ax.fill_between(x, m - s, m + s, color=SERIES[0], alpha=0.15, linewidth=0)
    ax.plot(x, m, color=SERIES[0], linewidth=2.0, marker="o", markersize=5, label="Project score (+/- 1 SD)")
    ax.set_xlabel("Training children per fold (subsample of the fold's training rows)", color=INK2, fontsize=9)
    ax.set_ylabel("Weighted F1 on the fixed validation fold", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
    _save(fig, path)
    return fig


def plot_ablation(items: dict, path=None):
    """Project score (mean over the 5 folds, +/- 1 SD) of named variants. ``items`` maps a label to a per-fold
    DataFrame with a 'score' column; the bars keep the dict order. Returns the figure."""
    labels = list(items)
    mean = np.array([float(items[k]["score"].mean()) for k in labels])
    sd = np.array([float(items[k]["score"].std(ddof=1)) for k in labels])
    fig, ax = plt.subplots(figsize=(max(5.0, 1.1 * len(labels) + 1.5), 4.0), facecolor=SURFACE)
    _style(ax)
    x = np.arange(len(labels))
    ax.bar(x, mean, width=0.6, color=[SERIES[0] if k == "FINAL" else SERIES[1] if k != labels[-1] else INK2
                                      for k in labels], zorder=2)
    ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK, elinewidth=1.0, capsize=3, zorder=3)
    for xi, m in zip(x, mean):
        ax.text(xi, 0.02, f"{m:.3f}", ha="center", va="bottom", fontsize=8, color=SURFACE, zorder=4)
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel("Project score (mean weighted F1)", color=INK2, fontsize=9)
    ax.set_ylim(0, min(1.0, float(np.max(mean + sd)) * 1.12 + 0.02))
    _save(fig, path)
    plt.close(fig)
    return fig
