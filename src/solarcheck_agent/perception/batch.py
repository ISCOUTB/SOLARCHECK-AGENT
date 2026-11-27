import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from solarcheck_agent.decision.policy import decide_class_probabilities
from solarcheck_agent.perception.preprocessing import preprocess_real_image
from solarcheck_agent.recommendation.locations import GridLocation, load_grid_locations


PROJECT_ROOT = Path(__file__).resolve().parents[3]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
OM_CSV_FIELDS = [
    "ID predicción",
    "Versión modelo",
    "Orden",
    "Referencia provisional",
    "Ubicación",
    "Bloque",
    "Fila",
    "Columna",
    "Imagen",
    "Prioridad de inspección",
    "Requiere revisión",
    "Clase sugerida",
    "Confianza de clase",
    "Probabilidad de anomalía",
    "Umbral de revisión",
    "Motivo",
    "Recomendación",
    "Resultado de campo",
    "Clase confirmada",
    "Observaciones",
    "Revisor",
    "Fecha de revisión",
]


@dataclass(frozen=True)
class ModelBundle:
    classifier: Pipeline
    healthy_class: str
    anomaly_threshold: float
    model_version: str


def load_model_bundle(model_path: Path) -> ModelBundle:
    raw_bundle = joblib.load(model_path)
    if not isinstance(raw_bundle, dict):
        raise ValueError("El archivo no contiene un paquete de modelo válido.")

    classifier = raw_bundle.get("classifier")
    healthy_class = raw_bundle.get("healthy_class")
    threshold = raw_bundle.get("anomaly_threshold")
    model_version = raw_bundle.get("model_version", model_path.stem)
    if not isinstance(classifier, Pipeline) or not hasattr(classifier, "predict_proba"):
        raise ValueError("El paquete no contiene un clasificador con predict_proba.")
    if not isinstance(healthy_class, str) or healthy_class not in classifier.classes_:
        raise ValueError("La clase sana del paquete no coincide con las clases del modelo.")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("El paquete contiene una versión de modelo inválida.")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or not 0.0 <= threshold <= 1.0
    ):
        raise ValueError("El paquete contiene un umbral de anomalía inválido.")

    return ModelBundle(
        classifier=classifier,
        healthy_class=healthy_class,
        anomaly_threshold=float(threshold),
        model_version=model_version,
    )


def predict_directory(
    input_dir: Path,
    model_path: Path,
    output_path: Path,
    locations_path: Path | None = None,
) -> dict[str, object]:
    root = input_dir.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(
            f"No existe la ruta de entrada: {root}. "
            "Comprueba la ruta o crea la carpeta antes de ejecutar la inferencia."
        )
    if root.is_file():
        if root.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(
                f"Formato no compatible: {root.suffix or '(sin extensión)'}. "
                "Usa JPG, JPEG o PNG."
            )
        image_paths = [root]
        input_type = "single_image"
        input_source = root.name
    elif root.is_dir():
        image_paths = sorted(
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        input_type = "directory"
        input_source = root.name
    else:
        raise ValueError(f"La ruta de entrada no es un archivo ni una carpeta: {root}")

    if not image_paths:
        raise ValueError(
            f"No se encontraron imágenes JPG, JPEG o PNG en {root}. "
            "Copia al menos una imagen térmica con un solo módulo en esa carpeta."
        )

    bundle = load_model_bundle(model_path)
    grid_locations = (
        load_grid_locations(locations_path)
        if locations_path is not None
        else {}
    )
    classes = [str(class_name) for class_name in bundle.classifier.classes_]
    results: list[dict[str, object]] = []
    matched_locations: set[str] = set()
    for image_path in image_paths:
        features, image_info = preprocess_real_image(image_path)
        features = features.reshape(1, -1)
        probabilities = bundle.classifier.predict_proba(features)[0]
        decision = decide_class_probabilities(
            probabilities,
            classes,
            bundle.anomaly_threshold,
            healthy_class=bundle.healthy_class,
        )
        result = asdict(decision)
        if input_type == "single_image":
            relative_image_path = Path(image_path.name)
        else:
            relative_image_path = image_path.relative_to(root)
        image_reference = relative_image_path.as_posix()
        location: GridLocation | None = grid_locations.get(image_reference)
        if location is not None:
            matched_locations.add(image_reference)
        result["image"] = image_reference
        result["prediction_id"] = uuid4().hex
        result["model_version"] = bundle.model_version
        result["reference"] = relative_image_path.with_suffix("").as_posix()
        result["location"] = location.to_dict() if location else None
        result["location_label"] = location.label if location else None
        result["decision_reason"] = (
            f"Probabilidad de anomalía ({decision.anomaly_probability:.3f}) "
            f"{'>=' if decision.anomaly_detected else '<'} "
            f"umbral de revisión ({bundle.anomaly_threshold:.3f})."
        )
        result["class_probabilities"] = {
            class_name: float(probability)
            for class_name, probability in zip(classes, probabilities)
        }
        result["input_image"] = image_info
        results.append(result)

    results.sort(
        key=lambda result: (
            not result["requires_review"],
            -result["anomaly_probability"],
            result["image"],
        )
    )
    csv_path = output_path.with_suffix(".csv")
    report: dict[str, object] = {
        "input_source": input_source,
        "input_type": input_type,
        "model": model_path.name,
        "model_version": bundle.model_version,
        "healthy_class": bundle.healthy_class,
        "anomaly_threshold": bundle.anomaly_threshold,
        "priority_policy": (
            "Ordenar por probabilidad de anomalía descendente; "
            "prioritaria significa revisión humana, no severidad técnica."
        ),
        "images_processed": len(results),
        "images_for_review": sum(
            bool(result["requires_review"]) for result in results
        ),
        "routine_cases": sum(
            not bool(result["requires_review"]) for result in results
        ),
        "locations_available": bool(matched_locations),
        "location_file": locations_path.name if locations_path else None,
        "images_with_location": len(matched_locations),
        "images_without_location": len(results) - len(matched_locations),
        "unmatched_location_records": len(
            set(grid_locations) - matched_locations
        ),
        "route_generated": False,
        "route_note": (
            "Se asocian filas/columnas; no se calcula un recorrido ni distancia."
        ),
        "csv_report": csv_path.name,
        "real_world_validation": False,
        "input_assumptions": [
            "Each file contains one cropped solar module, not a full aerial image.",
            "The image is a thermal rendering whose grayscale intensities are compatible with the training data.",
            "RGB thermal palettes are converted to luminance; this does not recover radiometric temperatures.",
        ],
        "ranking": "Anomalies first, ordered by anomaly probability descending.",
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=OM_CSV_FIELDS,
            delimiter=";",
        )
        writer.writeheader()
        for order, result in enumerate(results, start=1):
            writer.writerow(
                {
                    "ID predicción": result["prediction_id"],
                    "Versión modelo": bundle.model_version,
                    "Orden": order,
                    "Referencia provisional": result["reference"],
                    "Ubicación": result["location_label"] or "",
                    "Bloque": result["location"]["block"] if result["location"] else "",
                    "Fila": result["location"]["row"] if result["location"] else "",
                    "Columna": result["location"]["column"] if result["location"] else "",
                    "Imagen": result["image"],
                    "Prioridad de inspección": result["inspection_priority"],
                    "Requiere revisión": "Sí" if result["requires_review"] else "No",
                    "Clase sugerida": result["predicted_class"],
                    "Confianza de clase": f"{result['confidence']:.6f}",
                    "Probabilidad de anomalía": f"{result['anomaly_probability']:.6f}",
                    "Umbral de revisión": f"{bundle.anomaly_threshold:.6f}",
                    "Motivo": result["decision_reason"],
                    "Recomendación": result["recommendation"],
                    "Resultado de campo": "Pendiente",
                    "Clase confirmada": "",
                    "Observaciones": "",
                    "Revisor": "",
                    "Fecha de revisión": "",
                }
            )
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Clasifica por lotes imágenes térmicas con un módulo por archivo. "
            "Las imágenes se orientan según EXIF y se redimensionan a 24 x 40."
        )
    )
    parser.add_argument(
        "--input-dir",
        "--input-image",
        "--input",
        dest="input_path",
        type=Path,
        required=True,
        help="Imagen individual JPG/JPEG/PNG o carpeta con imágenes térmicas.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "models" / "solarcheck_model.joblib",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "reports" / "inference_report.json",
    )
    parser.add_argument(
        "--locations",
        type=Path,
        help=(
            "CSV separado por punto y coma con columnas imagen;fila;columna "
            "y bloque opcional."
        ),
    )
    args = parser.parse_args(argv)

    report = predict_directory(
        args.input_path,
        args.model,
        args.output,
        locations_path=args.locations,
    )
    print(f"Imágenes procesadas: {report['images_processed']}")
    print(f"Casos para revisión: {report['images_for_review']}")
    print(
        "Imágenes con ubicación: "
        f"{report['images_with_location']}/{report['images_processed']}"
    )
    print(f"Reporte guardado en: {args.output}")
    print(f"Cola O&M guardada en: {args.output.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
