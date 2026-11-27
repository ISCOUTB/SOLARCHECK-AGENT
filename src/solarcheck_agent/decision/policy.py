from dataclasses import dataclass

import numpy as np
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
from sklearn.pipeline import Pipeline

from solarcheck_agent.evaluation.metrics import HEALTHY_CLASS


@dataclass(frozen=True)
class ImageDecision:
    predicted_class: str
    confidence: float
    anomaly_probability: float
    anomaly_detected: bool
    requires_review: bool
    priority: str
    inspection_priority: str
    recommendation: str


def decide_class_probabilities(
    class_probabilities: np.ndarray,
    classes: list[str],
    anomaly_threshold: float,
    healthy_class: str = HEALTHY_CLASS,
) -> ImageDecision:
    probabilities = np.asarray(class_probabilities, dtype=np.float64)
    if probabilities.ndim != 1 or len(probabilities) != len(classes) or not classes:
        raise ValueError("Se requiere una probabilidad por cada clase del modelo.")
    if len(set(classes)) != len(classes):
        raise ValueError("La lista de clases contiene duplicados.")
    if healthy_class not in classes:
        raise ValueError(f"El modelo no contiene la clase {healthy_class!r}.")
    if not 0.0 <= anomaly_threshold <= 1.0:
        raise ValueError("anomaly_threshold debe estar en el intervalo [0, 1].")
    if (
        not np.all(np.isfinite(probabilities))
        or np.any((probabilities < 0.0) | (probabilities > 1.0))
        or not np.isclose(np.sum(probabilities), 1.0, atol=1e-5)
    ):
        raise ValueError("Las probabilidades deben ser válidas y sumar 1.")

    healthy_index = classes.index(healthy_class)
    anomaly_probability = 1.0 - float(probabilities[healthy_index])
    anomaly_detected = anomaly_probability >= anomaly_threshold
    if anomaly_detected:
        anomaly_indices = [
            index for index, class_name in enumerate(classes)
            if class_name != healthy_class
        ]
        predicted_index = max(
            anomaly_indices,
            key=lambda index: probabilities[index],
        )
    else:
        predicted_index = healthy_index

    return ImageDecision(
        predicted_class=classes[predicted_index],
        confidence=float(probabilities[predicted_index]),
        anomaly_probability=anomaly_probability,
        anomaly_detected=anomaly_detected,
        requires_review=anomaly_detected,
        priority="high" if anomaly_detected else "routine",
        inspection_priority="Prioritaria" if anomaly_detected else "Rutinaria",
        recommendation=(
            "Enviar a revisión técnica prioritaria."
            if anomaly_detected
            else "Sin alerta automática; mantener inspección rutinaria."
        ),
    )


def anomaly_probabilities(model: Pipeline, features: np.ndarray) -> np.ndarray:
    classes = list(model.classes_)
    if HEALTHY_CLASS not in classes:
        raise ValueError(f"El modelo no contiene la clase {HEALTHY_CLASS!r}.")
    healthy_index = classes.index(HEALTHY_CLASS)
    class_probabilities = model.predict_proba(features)
    return 1.0 - class_probabilities[:, healthy_index]


def select_anomaly_threshold(
    labels: np.ndarray,
    anomaly_scores: np.ndarray,
    minimum_recall: float = 0.90,
) -> dict[str, float]:
    actual_anomaly, scores = _validate_inputs(labels, anomaly_scores)
    if not 0.0 < minimum_recall <= 1.0:
        raise ValueError("minimum_recall debe estar en el intervalo (0, 1].")
    if not np.any(actual_anomaly) or np.all(actual_anomaly):
        raise ValueError("La calibración requiere ejemplos sanos y anómalos.")

    precision, recall, thresholds = precision_recall_curve(
        actual_anomaly,
        scores,
    )
    eligible = np.flatnonzero(recall[:-1] >= minimum_recall)
    if eligible.size == 0:
        raise ValueError(
            f"No existe un umbral que alcance recall >= {minimum_recall:.2f}."
        )

    best_index = max(
        eligible,
        key=lambda index: (precision[index], thresholds[index]),
    )
    threshold = float(thresholds[best_index])
    return {
        "threshold": threshold,
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
    }


def anomaly_metrics_at_threshold(
    labels: np.ndarray,
    anomaly_scores: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    actual_anomaly, scores = _validate_inputs(labels, anomaly_scores)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold debe estar en el intervalo [0, 1].")

    predicted_anomaly = scores >= threshold
    return {
        "threshold": float(threshold),
        "precision": float(
            precision_score(actual_anomaly, predicted_anomaly, zero_division=0)
        ),
        "recall": float(
            recall_score(actual_anomaly, predicted_anomaly, zero_division=0)
        ),
        "false_positives": int(np.count_nonzero(predicted_anomaly & ~actual_anomaly)),
        "false_negatives": int(np.count_nonzero(~predicted_anomaly & actual_anomaly)),
    }


def _validate_inputs(
    labels: np.ndarray,
    anomaly_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    scores = np.asarray(anomaly_scores, dtype=np.float64)
    if labels.ndim != 1 or scores.ndim != 1 or len(labels) != len(scores):
        raise ValueError("labels y anomaly_scores deben ser vectores de igual longitud.")
    if len(labels) == 0:
        raise ValueError("No se pueden evaluar vectores vacíos.")
    if not np.all(np.isfinite(scores)) or np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError("anomaly_scores debe contener probabilidades entre 0 y 1.")
    return labels != HEALTHY_CLASS, scores
