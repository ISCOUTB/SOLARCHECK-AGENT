import argparse
import csv
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


REQUIRED_FIELDS = {
    "ID predicción",
    "Versión modelo",
    "Requiere revisión",
    "Clase sugerida",
    "Resultado de campo",
    "Clase confirmada",
}
HEALTHY_CLASS = "No-Anomaly"


def evaluate_feedback_files(input_paths: list[Path]) -> dict[str, object]:
    if not input_paths:
        raise ValueError("Se requiere al menos un CSV de inferencia.")

    model_records: dict[str, list[dict[str, object]]] = defaultdict(list)
    version_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"predictions": 0, "reviewed": 0, "pending": 0, "inconclusive": 0}
    )
    prediction_ids: set[str] = set()
    totals = {"predictions": 0, "reviewed": 0, "pending": 0, "inconclusive": 0}

    for input_path in input_paths:
        with input_path.open(encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file, delimiter=";")
            fields = set(reader.fieldnames or [])
            missing_fields = REQUIRED_FIELDS - fields
            if missing_fields:
                missing = ", ".join(sorted(missing_fields))
                raise ValueError(
                    f"El CSV {input_path} no contiene las columnas requeridas: {missing}"
                )

            for row_number, row in enumerate(reader, start=2):
                prediction_id = (row["ID predicción"] or "").strip()
                model_version = (row["Versión modelo"] or "").strip()
                if not prediction_id or not model_version:
                    raise ValueError(
                        f"Falta el ID de predicción o la versión del modelo "
                        f"en {input_path}, fila {row_number}."
                    )
                if prediction_id in prediction_ids:
                    raise ValueError(
                        f"ID de predicción duplicado {prediction_id!r} "
                        f"en {input_path}, fila {row_number}."
                    )
                prediction_ids.add(prediction_id)
                totals["predictions"] += 1
                version_counts[model_version]["predictions"] += 1

                field_result = normalize_feedback_value(row["Resultado de campo"])
                if field_result in {"", "pendiente"}:
                    totals["pending"] += 1
                    version_counts[model_version]["pending"] += 1
                    continue
                if field_result == "no concluyente":
                    totals["inconclusive"] += 1
                    version_counts[model_version]["inconclusive"] += 1
                    continue
                if field_result not in {"anomalia", "sin anomalia"}:
                    raise ValueError(
                        f"Resultado de campo inválido en {input_path}, fila "
                        f"{row_number}: {row['Resultado de campo']!r}. Usa "
                        "'Anomalía', 'Sin anomalía', 'No concluyente' o déjalo pendiente."
                    )

                predicted_alert = _parse_alert(
                    row["Requiere revisión"],
                    input_path,
                    row_number,
                )
                confirmed_class = (row["Clase confirmada"] or "").strip()
                if field_result == "sin anomalia":
                    if confirmed_class and confirmed_class != HEALTHY_CLASS:
                        raise ValueError(
                            f"La fila {row_number} indica 'Sin anomalía' pero "
                            f"la clase confirmada es {confirmed_class!r}."
                        )
                    confirmed_class = HEALTHY_CLASS
                elif confirmed_class == HEALTHY_CLASS:
                    raise ValueError(
                        f"La fila {row_number} indica una anomalía, pero la "
                        f"clase confirmada es {HEALTHY_CLASS!r}."
                    )

                model_records[model_version].append(
                    {
                        "actual_anomaly": field_result == "anomalia",
                        "predicted_alert": predicted_alert,
                        "actual_class": confirmed_class,
                        "predicted_class": (row["Clase sugerida"] or "").strip(),
                    }
                )
                totals["reviewed"] += 1
                version_counts[model_version]["reviewed"] += 1

    return {
        "status": "evaluated" if totals["reviewed"] else "no_labeled_feedback",
        "source_files": [str(path) for path in input_paths],
        "counts": totals,
        "metrics_by_model_version": {
            version: {
                "counts": version_counts[version],
                **_calculate_metrics(model_records[version]),
            }
            for version in sorted(version_counts)
        },
        "label_guide": {
            "Resultado de campo": [
                "Anomalía",
                "Sin anomalía",
                "No concluyente",
                "Pendiente",
            ],
            "Clase confirmada": (
                "Obligatoria para métricas multiclase de anomalías; "
                f"usa {HEALTHY_CLASS!r} para paneles sin anomalía."
            ),
        },
    }


def _calculate_metrics(records: list[dict[str, object]]) -> dict[str, object]:
    if not records:
        return {
            "labeled_samples": 0,
            "binary": None,
            "multiclass": None,
        }
    actual_anomaly = np.asarray(
        [record["actual_anomaly"] for record in records],
        dtype=bool,
    )
    predicted_alert = np.asarray(
        [record["predicted_alert"] for record in records],
        dtype=bool,
    )
    class_records = [
        record
        for record in records
        if record["actual_class"] and record["predicted_class"]
    ]
    classification_metrics: dict[str, object] | None = None
    if class_records:
        actual_classes = [str(record["actual_class"]) for record in class_records]
        predicted_classes = [
            str(record["predicted_class"]) for record in class_records
        ]
        classes = sorted(set(actual_classes) | set(predicted_classes))
        classification_metrics = {
            "labeled_samples": len(class_records),
            "top1_accuracy": float(
                accuracy_score(actual_classes, predicted_classes)
            ),
            "macro_f1": float(
                f1_score(
                    actual_classes,
                    predicted_classes,
                    labels=classes,
                    average="macro",
                    zero_division=0,
                )
            ),
            "classes": classes,
        }

    true_positive = int(np.count_nonzero(actual_anomaly & predicted_alert))
    false_positive = int(np.count_nonzero(~actual_anomaly & predicted_alert))
    false_negative = int(np.count_nonzero(actual_anomaly & ~predicted_alert))
    true_negative = int(np.count_nonzero(~actual_anomaly & ~predicted_alert))
    return {
        "labeled_samples": len(records),
        "binary": {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
            "precision": float(
                precision_score(actual_anomaly, predicted_alert, zero_division=0)
            ),
            "recall": float(
                recall_score(actual_anomaly, predicted_alert, zero_division=0)
            ),
            "f1": float(
                f1_score(actual_anomaly, predicted_alert, zero_division=0)
            ),
        },
        "multiclass": classification_metrics,
    }


def _parse_alert(value: str | None, path: Path, row_number: int) -> bool:
    normalized = normalize_feedback_value(value)
    if normalized in {"si", "yes", "true"}:
        return True
    if normalized in {"no", "false"}:
        return False
    raise ValueError(
        f"Valor inválido en 'Requiere revisión' en {path}, fila {row_number}: "
        f"{value!r}."
    )


def normalize_feedback_value(value: str | None) -> str:
    normalized = unicodedata.normalize("NFKD", value or "")
    without_accents = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
    return without_accents.strip().casefold()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evalúa la retroalimentación técnica de inferencias de campo."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        nargs="+",
        required=True,
        help="Uno o varios CSV de O&M completados por técnicos.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Ruta del reporte JSON de validación de campo.",
    )
    args = parser.parse_args(argv)

    report = evaluate_feedback_files(args.input_csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Predicciones revisadas: {report['counts']['reviewed']}")
    print(f"Pendientes: {report['counts']['pending']}")
    print(f"Inconclusas: {report['counts']['inconclusive']}")
    print(f"Reporte guardado en: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
