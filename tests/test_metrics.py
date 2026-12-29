import numpy as np

from src.metrics import compute_classification_metrics


def test_perfect_predictions():
    y = np.array([0, 1, 2, 0, 1, 2])
    m = compute_classification_metrics(y, y, num_classes=3, label_names=["a", "b", "c"])
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert len(m["per_class"]) == 3
    assert np.array(m["confusion_matrix"]).trace() == 6


def test_per_class_metrics_on_errors():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    m = compute_classification_metrics(y_true, y_pred, num_classes=3)
    assert 0 < m["accuracy"] < 1
    assert len(m["per_class"]) == 3
    assert sum(x["support"] for x in m["per_class"]) == 6
    assert m["per_class"][2]["support"] == 2


def test_top3_accuracy():
    y = np.array([0, 1])
    probs = np.array([[0.5, 0.3, 0.2], [0.2, 0.4, 0.4]])
    m = compute_classification_metrics(y, np.array([0, 1]), probs, num_classes=3)
    assert m["top3_accuracy"] == 1.0
