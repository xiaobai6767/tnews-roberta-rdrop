"""Classification metrics used by training, evaluation and the report."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def compute_classification_metrics(
    y_true, y_pred, probabilities=None, num_classes: int = 15, label_names=None
) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), average=None, zero_division=0
    )
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "per_class": [
            {
                "label_id": i,
                "label_name": label_names[i] if label_names else str(i),
                "precision": round(float(p[i]), 6),
                "recall": round(float(r[i]), 6),
                "f1": round(float(f1[i]), 6),
                "support": int(support[i]),
            }
            for i in range(num_classes)
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(num_classes))).tolist(),
    }
    if probabilities is not None:
        probs = np.asarray(probabilities, dtype=np.float64)
        metrics["mean_confidence"] = round(float(probs.max(axis=1).mean()), 6)
        metrics["top3_accuracy"] = round(float(np.mean([y_true[i] in np.argsort(-probs[i])[:3] for i in range(len(y_true))])), 6)
    return metrics
