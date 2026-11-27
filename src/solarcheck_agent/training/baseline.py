import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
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
    groups: np.ndarray | None = None,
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

    if groups is not None:
        return _grouped_split_indices(labels, groups, random_state)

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


def _grouped_split_indices(
    labels: np.ndarray,
    groups: np.ndarray,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(groups) != len(labels):
        raise ValueError("groups debe contener un identificador por imagen.")
    if len(np.unique(groups)) < 10:
        raise ValueError("Se necesitan al menos 10 grupos para separar los datos.")

    group_counts = {
        str(class_name): len(np.unique(groups[labels == class_name]))
        for class_name in np.unique(labels)
    }
    insufficient = {
        class_name: count
        for class_name, count in group_counts.items()
        if count < 10
    }
    if insufficient:
        raise ValueError(
            "Cada clase necesita al menos 10 grupos para una partición "
            f"sin duplicados entre conjuntos. Grupos insuficientes: {insufficient}"
        )

    splitter = StratifiedGroupKFold(
        n_splits=10,
        shuffle=True,
        random_state=random_state,
    )
    folds = [
        test_indices
        for _, test_indices in splitter.split(
            np.zeros(len(labels)),
            labels,
            groups,
        )
    ]
    holdout_indices = np.sort(np.concatenate(folds[:3]))
    train_indices = np.setdiff1d(np.arange(len(labels)), holdout_indices)
    holdout_splitter = StratifiedGroupKFold(
        n_splits=2,
        shuffle=True,
        random_state=random_state + 1,
    )
    validation_relative, test_relative = next(
        holdout_splitter.split(
            np.zeros(len(holdout_indices)),
            labels[holdout_indices],
            groups[holdout_indices],
        )
    )
    validation_indices = np.sort(holdout_indices[validation_relative])
    test_indices = np.sort(holdout_indices[test_relative])

    train_groups = set(groups[train_indices])
    validation_groups = set(groups[validation_indices])
    test_groups = set(groups[test_indices])
    if (
        train_groups & validation_groups
        or train_groups & test_groups
        or validation_groups & test_groups
    ):
        raise RuntimeError("La partición agrupada separó imágenes duplicadas.")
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
    groups: np.ndarray | None = None,
) -> tuple[Pipeline, dict[str, object]]:
    train_indices, validation_indices, test_indices = split_indices(
        labels,
        random_state=random_state,
        groups=groups,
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
