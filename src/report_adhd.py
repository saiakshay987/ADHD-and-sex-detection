"""[B] Reporting helpers for the ADHD experiments: confusion matrices and subgroup tables.

plot_confusion   (A1)  confusion matrix with counts (and row percentages) and labelled axes
subgroup_table   (A4)  ADHD precision / recall / F1 in female-ADHD, male-ADHD, female-control,
                       male-control children, from the saved out-of-fold predictions of a row
Both only read out-of-fold predictions of train-dev children.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from src import features, results  # noqa: E402
from src.metrics import per_group_report  # noqa: E402


def plot_confusion(y_true, y_pred, title: str, path, class_names: Sequence[str] = ("0", "1"),
                   xlabel: str = "Predicted label", ylabel: str = "True label"):
    """Confusion matrix for a binary target, saved to ``path`` (PNG).

    Each cell shows the count and, below it, the share of its true class (row percentage). Rows are
    the true labels, columns the predictions. Returns the 2x2 count matrix.
    """
    cm = confusion_matrix(np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int), labels=[0, 1])
    row_pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({100 * row_pct[i, j]:.0f}%)", ha="center", va="center",
                    color="white" if row_pct[i, j] > 0.55 else "black", fontsize=12)
    ax.set_xticks([0, 1], labels=list(class_names))
    ax.set_yticks([0, 1], labels=list(class_names))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="share of true class")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return cm


def subgroup_table(exp_id: str) -> pd.DataFrame:
    """ADHD precision, recall and F1 per group for the saved row ``exp_id`` (out-of-fold predictions).

    Groups: female-ADHD, male-ADHD, female-control, male-control. Control groups have no positives,
    so their recall and F1 are NaN; precision is NaN when nothing was predicted positive there.
    Columns: exp_id, group, n, precision, recall, f1, accuracy, pred_pos_rate.
    """
    oof = results.load_oof(exp_id)
    y_a, y_s = features.get_labels(oof.index)
    tab = per_group_report(y_a.loc[oof.index], y_s.loc[oof.index], oof["pred_adhd"].to_numpy())
    return tab.reset_index().assign(exp_id=exp_id)[
        ["exp_id", "group", "n", "precision", "recall", "f1", "accuracy", "pred_pos_rate"]]


def sex_subgroup_table(exp_id: str) -> pd.DataFrame:
    """ADHD precision, recall and F1 among all girls and among all boys (out-of-fold predictions of ``exp_id``).

    Complements subgroup_table: inside one of the four groups precision is trivially 1 or 0, while inside a
    sex both classes are present, so all three scores are meaningful.
    """
    from sklearn.metrics import f1_score, precision_score, recall_score
    oof = results.load_oof(exp_id)
    y_a, y_s = features.get_labels(oof.index)
    y_a, y_s = y_a.loc[oof.index].to_numpy(), y_s.loc[oof.index].to_numpy()
    pred = oof["pred_adhd"].to_numpy()
    rows = []
    for name, m in (("girls", y_s == 1), ("boys", y_s == 0)):
        rows.append({"exp_id": exp_id, "group": name, "n": int(m.sum()), "n_adhd": int(y_a[m].sum()),
                     "precision": precision_score(y_a[m], pred[m], zero_division=0),
                     "recall": recall_score(y_a[m], pred[m], zero_division=0),
                     "f1": f1_score(y_a[m], pred[m], zero_division=0), "pred_pos_rate": float(pred[m].mean())})
    return pd.DataFrame(rows)
