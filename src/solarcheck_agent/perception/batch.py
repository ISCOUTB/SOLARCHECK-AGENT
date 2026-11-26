import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from solarcheck_agent.decision.policy import decide_class_probabilities
from solarcheck_agent.perception.preprocessing import preprocess_real_image


PROJECT_ROOT = Path(__file__).resolve().parents[3]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class ModelBundle:
    classifier: Pipeline
    healthy_class: str
    anomaly_threshold: float


def load_model_bundle(model_path: Path) -> ModelBundle:
    raw_bundle = joblib.load(model_path)
    if not isinstance(raw_bundle, dict):
        raise ValueError("El archivo no contiene un paquete de modelo válido.")

    classifier = raw_bundle.get("classifier")
    healthy_class = raw_bundle.get("healthy_class")
    threshold = raw_bundle.get("anomaly_threshold")
    if not isinstance(classifier, Pipeline) or not hasattr(classifier, "predict_proba"):
        raise ValueError("El paquete no contiene un clasificador con predict_proba.")
    if not isinstance(healthy_class, str) or healthy_class not in classifier.classes_:
        raise ValueError("La clase sana del paquete no coincide con las clases del modelo.")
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
    )


def predict_directory(
    input_dir: Path,
    model_path: Path,
    output_path: Path,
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
    classes = [str(class_name) for class_name in bundle.classifier.classes_]
    results: list[dict[str, object]] = []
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
        result["image"] = (
            image_path.name
            if input_type == "single_image"
            else image_path.relative_to(root).as_posix()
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
    report: dict[str, object] = {
        "input_source": input_source,
        "input_type": input_type,
        "model": model_path.name,
        "healthy_class": bundle.healthy_class,
        "anomaly_threshold": bundle.anomaly_threshold,
        "images_processed": len(results),
        "images_for_review": sum(
            bool(result["requires_review"]) for result in results
        ),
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
        default=PROJECT_ROOT / "outputs" / "models" / "baseline_logistic.joblib",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "reports" / "inference_report.json",
    )
    args = parser.parse_args(argv)

    report = predict_directory(args.input_path, args.model, args.output)
    print(f"Imágenes procesadas: {report['images_processed']}")
    print(f"Casos para revisión: {report['images_for_review']}")
    print(f"Reporte guardado en: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
