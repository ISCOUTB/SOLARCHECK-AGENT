import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from solarcheck_agent.evaluation.field_feedback import normalize_feedback_value
from solarcheck_agent.perception.preprocessing import preprocess_real_image


HEALTHY_CLASS = "No-Anomaly"
REQUIRED_FIELDS = {
    "ID predicción",
    "Imagen",
    "Resultado de campo",
    "Clase confirmada",
}


@dataclass(frozen=True)
class FieldTrainingData:
    features: np.ndarray
    labels: np.ndarray
    included_images: int
    pending_images: int
    inconclusive_images: int
    source_files: tuple[str, ...]


def load_field_training_data(
    input_paths: list[Path],
    image_root: Path,
    known_classes: set[str],
) -> FieldTrainingData:
    if not input_paths:
        raise ValueError("Se requiere al menos un CSV de retroalimentación.")
    if not known_classes:
        raise ValueError("No hay clases conocidas para validar las etiquetas.")

    root = image_root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"No existe la carpeta de imágenes: {root}")

    used_prediction_ids: set[str] = set()
    used_image_paths: set[Path] = set()
    features: list[np.ndarray] = []
    labels: list[str] = []
    pending_images = 0
    inconclusive_images = 0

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
                if not prediction_id:
                    raise ValueError(
                        f"Falta el ID de predicción en {input_path}, fila {row_number}."
                    )
                if prediction_id in used_prediction_ids:
                    raise ValueError(
                        f"ID de predicción duplicado {prediction_id!r} "
                        f"en {input_path}, fila {row_number}."
                    )
                used_prediction_ids.add(prediction_id)

                field_result = normalize_feedback_value(row["Resultado de campo"])
                if field_result in {"", "pendiente"}:
                    pending_images += 1
                    continue
                if field_result == "no concluyente":
                    inconclusive_images += 1
                    continue
                if field_result not in {"anomalia", "sin anomalia"}:
                    raise ValueError(
                        f"Resultado de campo inválido en {input_path}, fila "
                        f"{row_number}: {row['Resultado de campo']!r}."
                    )

                confirmed_class = (row["Clase confirmada"] or "").strip()
                if field_result == "sin anomalia":
                    if confirmed_class and confirmed_class != HEALTHY_CLASS:
                        raise ValueError(
                            f"La fila {row_number} indica 'Sin anomalía' pero "
                            f"la clase confirmada es {confirmed_class!r}."
                        )
                    confirmed_class = HEALTHY_CLASS
                elif not confirmed_class or confirmed_class == HEALTHY_CLASS:
                    raise ValueError(
                        f"La fila {row_number} requiere una clase confirmada "
                        "de anomalía."
                    )
                if confirmed_class not in known_classes:
                    raise ValueError(
                        f"Clase confirmada desconocida en {input_path}, fila "
                        f"{row_number}: {confirmed_class!r}."
                    )

                image_reference = (row["Imagen"] or "").strip()
                if not image_reference:
                    raise ValueError(
                        f"Falta la ruta de imagen en {input_path}, fila {row_number}."
                    )
                image_path = (root / image_reference).resolve()
                try:
                    image_path.relative_to(root)
                except ValueError as exc:
                    raise ValueError(
                        f"La ruta de imagen sale del directorio indicado: "
                        f"{image_reference}"
                    ) from exc
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"No se encontró la imagen de campo: {image_path}"
                    )
                if image_path in used_image_paths:
                    raise ValueError(
                        f"La imagen de campo aparece más de una vez: {image_reference}"
                    )
                used_image_paths.add(image_path)

                feature_vector, _ = preprocess_real_image(image_path)
                features.append(feature_vector)
                labels.append(confirmed_class)

    if not features:
        raise ValueError(
            "No hay imágenes de campo con resultado concluyente y clase válida."
        )
    return FieldTrainingData(
        features=np.stack(features),
        labels=np.asarray(labels),
        included_images=len(labels),
        pending_images=pending_images,
        inconclusive_images=inconclusive_images,
        source_files=tuple(str(path) for path in input_paths),
    )
