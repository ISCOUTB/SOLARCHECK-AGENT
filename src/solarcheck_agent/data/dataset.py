import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from solarcheck_agent.perception.preprocessing import preprocess_image


@dataclass(frozen=True)
class LoadedDataset:
    features: np.ndarray
    labels: np.ndarray
    image_paths: tuple[str, ...]
    metadata_records: int
    missing_paths: tuple[str, ...]


def load_dataset(data_dir: Path, allow_missing: bool = False) -> LoadedDataset:
    root = data_dir.expanduser().resolve()
    metadata_path = root / "module_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de metadatos: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    if not isinstance(metadata, dict) or not metadata:
        raise ValueError("module_metadata.json debe ser un objeto JSON no vacío.")

    records: list[tuple[str, str, Path]] = []
    missing_paths: list[str] = []
    for record_id, record in metadata.items():
        if not isinstance(record, dict):
            raise ValueError(f"El registro {record_id!r} de metadatos no es un objeto.")
        image_filepath = record.get("image_filepath")
        anomaly_class = record.get("anomaly_class")
        if not isinstance(image_filepath, str) or not image_filepath:
            raise ValueError(f"El registro {record_id!r} no tiene image_filepath válido.")
        if not isinstance(anomaly_class, str) or not anomaly_class:
            raise ValueError(f"El registro {record_id!r} no tiene anomaly_class válida.")

        image_path = (root / image_filepath).resolve()
        try:
            image_path.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"La ruta de imagen sale del directorio del dataset: {image_filepath}"
            ) from exc

        if not image_path.is_file():
            missing_paths.append(image_filepath)
        else:
            records.append((image_filepath, anomaly_class, image_path))

    if missing_paths and not allow_missing:
        examples = ", ".join(missing_paths[:5])
        raise FileNotFoundError(
            f"Faltan {len(missing_paths)} imágenes referenciadas por los metadatos. "
            f"Ejemplos: {examples}. Usa --allow-missing solo para un prototipo parcial."
        )
    if not records:
        raise ValueError("No hay imágenes disponibles para cargar.")

    features: list[np.ndarray] = []
    labels: list[str] = []
    image_paths: list[str] = []
    for image_filepath, anomaly_class, image_path in records:
        features.append(preprocess_image(image_path))
        labels.append(anomaly_class)
        image_paths.append(image_filepath)

    return LoadedDataset(
        features=np.stack(features),
        labels=np.asarray(labels),
        image_paths=tuple(image_paths),
        metadata_records=len(metadata),
        missing_paths=tuple(missing_paths),
    )
