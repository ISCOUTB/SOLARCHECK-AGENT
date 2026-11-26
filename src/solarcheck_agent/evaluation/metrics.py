import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


HEALTHY_CLASS = "No-Anomaly"


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
) -> dict[str, object]:
    recalls = recall_score(
        y_true,
        y_pred,
        labels=classes,
        average=None,
        zero_division=0,
    )
    actual_anomaly = y_true != HEALTHY_CLASS
    predicted_anomaly = y_pred != HEALTHY_CLASS

    return {
        "samples": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "recall_per_class": {
            class_name: float(recall)
            for class_name, recall in zip(classes, recalls)
        },
        "binary_anomaly_recall": float(
            recall_score(actual_anomaly, predicted_anomaly, zero_division=0)
        ),
        "binary_anomaly_precision": float(
            precision_score(actual_anomaly, predicted_anomaly, zero_division=0)
        ),
    }
