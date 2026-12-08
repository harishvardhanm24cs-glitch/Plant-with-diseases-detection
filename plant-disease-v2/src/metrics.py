"""Masked multi-task evaluation metrics for PlantHealth AI V2."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def compute_masked_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict:
    """Compute accuracy and macro precision/recall/F1 over supervised samples only."""
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        yt = np.asarray(y_true)[m]
        yp = np.asarray(y_pred)[m]
    else:
        yt = np.asarray(y_true)
        yp = np.asarray(y_pred)

    if len(yt) == 0:
        return {"count": 0, "accuracy": None, "macro_precision": None, "macro_recall": None, "macro_f1": None}

    labels = sorted(set(yt.tolist()))
    mp, mr, mf1, _ = precision_recall_fscore_support(
        yt, yp, labels=labels, average="macro", zero_division=0
    )
    return {
        "count": int(len(yt)),
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf1), 4),
    }
