from collections.abc import Callable

import numpy as np
from sklearn.pipeline import Pipeline

from solarcheck_agent.decision.policy import (
    anomaly_metrics_at_threshold,
    anomaly_probabilities,
    select_anomaly_threshold,
)
from solarcheck_agent.evaluation.metrics import classification_metrics
from solarcheck_agent.training.baseline import (
    MINIMUM_ANOMALY_RECALL,
    build_baseline,
    split_indices,
)
from solarcheck_agent.training.cnn import build_cnn
from solarcheck_agent.training.hog_svm import build_hog_svm


def select_candidate_name(candidate_reports: dict[str, dict[str, object]]) -> str:
    if not candidate_reports:
        raise ValueError("Se necesita al menos un modelo para seleccionar.")
    return max(
        candidate_reports,
        key=lambda name: candidate_reports[name]["validation"]["macro_f1"],
    )


def compare_models(
    features: np.ndarray,
    labels: np.ndarray,
    random_state: int = 42,
    progress: Callable[[str], None] | None = None,
    additional_training_features: np.ndarray | None = None,
    additional_training_labels: np.ndarray | None = None,
    groups: np.ndarray | None = None,
) -> tuple[Pipeline, dict[str, object]]:
    train_indices, validation_indices, test_indices = split_indices(
        labels,
        random_state=random_state,
        groups=groups,
    )
    train_features, train_labels = features[train_indices], labels[train_indices]
    if (additional_training_features is None) != (
        additional_training_labels is None
    ):
        raise ValueError(
            "Las características y etiquetas de campo deben proporcionarse juntas."
        )
    if additional_training_features is not None:
        extra_features = np.asarray(additional_training_features)
        extra_labels = np.asarray(additional_training_labels)
        if (
            extra_features.ndim != 2
            or extra_features.shape[1] != features.shape[1]
            or extra_labels.ndim != 1
            or len(extra_features) != len(extra_labels)
        ):
            raise ValueError("El conjunto de campo tiene dimensiones incompatibles.")
        unknown_classes = set(np.unique(extra_labels)) - set(np.unique(labels))
        if unknown_classes:
            raise ValueError(
                f"El conjunto de campo contiene clases desconocidas: "
                f"{sorted(unknown_classes)}"
            )
        train_features = np.concatenate((train_features, extra_features))
        train_labels = np.concatenate((train_labels, extra_labels))
    validation_features = features[validation_indices]
    validation_labels = labels[validation_indices]
    candidates = {
        "pixel_logistic_regression": build_baseline(random_state=random_state),
        "hog_linear_svm": build_hog_svm(random_state=random_state),
        "small_cnn": build_cnn(random_state=random_state),
        "cnn_augmented_inverse_weights": build_cnn(
            random_state=random_state,
            epochs=20,
            augmentation=True,
            class_weight_power=1.0,
        ),
        "cnn_augmented_moderate_weights": build_cnn(
            random_state=random_state,
            epochs=20,
            augmentation=True,
            class_weight_power=0.5,
        ),
        "cnn_augmented_weight_0_7": build_cnn(
            random_state=random_state,
            epochs=20,
            augmentation=True,
            class_weight_power=0.7,
        ),
        "cnn_residual_augmented": build_cnn(
            random_state=random_state,
            epochs=20,
            augmentation=True,
            class_weight_power=0.5,
            architecture="residual",
        ),
    }

    candidate_reports: dict[str, dict[str, object]] = {}
    for candidate_name, candidate in candidates.items():
        if progress is not None:
            progress(f"Entrenando y validando {candidate_name}...")
        candidate.fit(train_features, train_labels)
        predictions = candidate.predict(validation_features)
        scores = anomaly_probabilities(candidate, validation_features)
        threshold = select_anomaly_threshold(
            validation_labels,
            scores,
            minimum_recall=MINIMUM_ANOMALY_RECALL,
        )
        candidate_reports[candidate_name] = {
            "validation": classification_metrics(
                validation_labels,
                predictions,
                [str(class_name) for class_name in candidate.classes_],
            ),
            "binary_decision": {
                "score": "1 - P(No-Anomaly)",
                "minimum_validation_recall": MINIMUM_ANOMALY_RECALL,
                "threshold": threshold["threshold"],
                "validation": anomaly_metrics_at_threshold(
                    validation_labels,
                    scores,
                    threshold["threshold"],
                ),
                "selection": (
                    "maximum validation precision subject to minimum recall"
                ),
            },
        }

    selected_name = select_candidate_name(candidate_reports)
    selected_model = candidates[selected_name]
    selected_threshold = candidate_reports[selected_name]["binary_decision"][
        "threshold"
    ]
    if progress is not None:
        progress(
            f"Modelo seleccionado por F1 macro de validación: {selected_name}. "
            "Evaluando una sola vez en prueba..."
        )

    test_features = features[test_indices]
    test_labels = labels[test_indices]
    test_predictions = selected_model.predict(test_features)
    test_scores = anomaly_probabilities(selected_model, test_features)
    selected_report = candidate_reports[selected_name]
    selected_report["binary_decision"]["test"] = anomaly_metrics_at_threshold(
        test_labels,
        test_scores,
        selected_threshold,
    )
    report: dict[str, object] = {
        "seed": random_state,
        "split_sizes": {
            "train": int(len(train_indices)),
            "validation": int(len(validation_indices)),
            "test": int(len(test_indices)),
            "field_training": (
                int(len(additional_training_labels))
                if additional_training_labels is not None
                else 0
            ),
        },
        "selection_metric": "validation macro F1",
        "split_method": (
            "stratified_group_70_15_15_approx"
            if groups is not None
            else "stratified_70_15_15"
        ),
        "selected_model": selected_name,
        "candidates": candidate_reports,
        "test": classification_metrics(
            test_labels,
            test_predictions,
            [str(class_name) for class_name in selected_model.classes_],
        ),
        "binary_decision": selected_report["binary_decision"],
    }
    return selected_model, report
