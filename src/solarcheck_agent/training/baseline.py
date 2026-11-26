import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from solarcheck_agent.decision.policy import (
    anomaly_metrics_at_threshold,
    anomaly_probabilities,
    select_anomaly_threshold,
)
from solarcheck_agent.evaluation.metrics import classification_metrics


MINIMUM_ANOMALY_RECALL = 0.90


def split_indices(
    labels: np.ndarray,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Se necesitan al menos dos clases para entrenar.")
    if np.min(counts) < 5:
        sparse = {
            class_name: int(count)
            for class_name, count in zip(classes, counts)
            if count < 5
        }
        raise ValueError(
            "Cada clase necesita al menos 5 imágenes para una partición "
            f"estratificada 70/15/15. Clases insuficientes: {sparse}"
        )

    indices = np.arange(len(labels))
    train_indices, holdout_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=random_state,
        stratify=labels,
    )
    validation_indices, test_indices = train_test_split(
        holdout_indices,
        test_size=0.50,
        random_state=random_state,
        stratify=labels[holdout_indices],
    )
    return train_indices, validation_indices, test_indices


def build_baseline(random_state: int = 42) -> Pipeline:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
            random_state=random_state,
        ),
    )


def train_baseline(
    features: np.ndarray,
    labels: np.ndarray,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, object]]:
    train_indices, validation_indices, test_indices = split_indices(
        labels,
        random_state=random_state,
    )
    model = build_baseline(random_state=random_state)
    model.fit(features[train_indices], labels[train_indices])
    classes = [str(class_name) for class_name in model.classes_]

    validation_predictions = model.predict(features[validation_indices])
    test_predictions = model.predict(features[test_indices])
    validation_scores = anomaly_probabilities(model, features[validation_indices])
    threshold_selection = select_anomaly_threshold(
        labels[validation_indices],
        validation_scores,
        minimum_recall=MINIMUM_ANOMALY_RECALL,
    )
    test_scores = anomaly_probabilities(model, features[test_indices])
    report = {
        "model": "standardized_pixel_intensity_logistic_regression",
        "seed": random_state,
        "split_sizes": {
            "train": int(len(train_indices)),
            "validation": int(len(validation_indices)),
            "test": int(len(test_indices)),
        },
        "classes": classes,
        "validation": classification_metrics(
            labels[validation_indices],
            validation_predictions,
            classes,
        ),
        "test": classification_metrics(
            labels[test_indices],
            test_predictions,
            classes,
        ),
        "binary_decision": {
            "score": "1 - P(No-Anomaly)",
            "minimum_validation_recall": MINIMUM_ANOMALY_RECALL,
            "threshold": threshold_selection["threshold"],
            "validation": anomaly_metrics_at_threshold(
                labels[validation_indices],
                validation_scores,
                threshold_selection["threshold"],
            ),
            "test": anomaly_metrics_at_threshold(
                labels[test_indices],
                test_scores,
                threshold_selection["threshold"],
            ),
            "selection": "maximum validation precision subject to minimum recall",
        },
    }
    return model, report
