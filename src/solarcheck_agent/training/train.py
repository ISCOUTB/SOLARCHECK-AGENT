import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np

from solarcheck_agent.data.dataset import load_dataset
from solarcheck_agent.training.comparison import compare_models
from solarcheck_agent.training.field_data import load_field_training_data


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compara modelos de clasificación para imágenes solares."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "InfraredSolarModules",
        help="Carpeta que contiene module_metadata.json y las imágenes.",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Permite entrenar con imágenes faltantes; el resultado queda marcado como preliminar.",
    )
    parser.add_argument(
        "--field-feedback-csv",
        type=Path,
        nargs="+",
        help="CSV O&M con retroalimentación concluyente para ampliar el entrenamiento.",
    )
    parser.add_argument(
        "--field-images-dir",
        type=Path,
        help="Carpeta raíz de las imágenes referenciadas por la retroalimentación.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--model-output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "models" / "solarcheck_model.joblib",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "reports" / "model_comparison_report.json",
    )
    args = parser.parse_args(argv)

    if (args.field_feedback_csv is None) != (args.field_images_dir is None):
        parser.error(
            "--field-feedback-csv y --field-images-dir deben usarse juntos."
        )
    dataset = load_dataset(args.data_dir, allow_missing=args.allow_missing)
    field_training = None
    if args.field_feedback_csv is not None and args.field_images_dir is not None:
        field_training = load_field_training_data(
            args.field_feedback_csv,
            args.field_images_dir,
            set(np.unique(dataset.labels)),
        )
    model, report = compare_models(
        dataset.features,
        dataset.labels,
        random_state=args.seed,
        progress=print,
        groups=dataset.groups,
        additional_training_features=(
            field_training.features if field_training is not None else None
        ),
        additional_training_labels=(
            field_training.labels if field_training is not None else None
        ),
    )
    model_version = f"{report['selected_model']}-{uuid4().hex[:12]}"
    report["model_version"] = model_version
    try:
        dataset_directory = str(args.data_dir.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        dataset_directory = args.data_dir.name
    report["dataset"] = {
        "directory": dataset_directory,
        "metadata_records": dataset.metadata_records,
        "images_loaded": len(dataset.labels),
        "missing_images": len(dataset.missing_paths),
        "exact_duplicate_groups": dataset.exact_duplicate_groups,
        "conflicting_duplicate_groups": dataset.conflicting_duplicate_groups,
        "class_counts": {
            class_name: int(count)
            for class_name, count in zip(
                *np.unique(dataset.labels, return_counts=True)
            )
        },
    }
    report["status"] = (
        "preliminary_partial_dataset"
        if dataset.missing_paths
        else "full_dataset_model_comparison"
    )
    report["field_feedback_training"] = (
        {
            "source_files": list(field_training.source_files),
            "images_used": field_training.included_images,
            "pending_images_excluded": field_training.pending_images,
            "inconclusive_images_excluded": field_training.inconclusive_images,
            "class_counts": {
                class_name: int(count)
                for class_name, count in zip(
                    *np.unique(field_training.labels, return_counts=True)
                )
            },
            "evaluation_note": (
                "Las imágenes de campo se agregaron solo a entrenamiento; "
                "validación y prueba permanecen en la partición del dataset base."
            ),
        }
        if field_training is not None
        else {"images_used": 0}
    )
    test_metrics = report["test"]
    binary_test_metrics = report["binary_decision"]["test"]
    if dataset.missing_paths:
        report["final_success_assessment"] = "preliminary_incomplete_dataset"
    else:
        report["final_success_assessment"] = (
            "meets_hito_1"
            if (
                test_metrics["macro_f1"] >= 0.60
                and binary_test_metrics["recall"] >= 0.90
                and binary_test_metrics["precision"] >= 0.85
                and min(test_metrics["recall_per_class"].values()) >= 0.30
            )
            else "does_not_meet_hito_1"
        )

    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    model_bundle = {
        "classifier": model,
        "healthy_class": "No-Anomaly",
        "anomaly_score": report["binary_decision"]["score"],
        "anomaly_threshold": report["binary_decision"]["threshold"],
        "model_version": model_version,
    }
    joblib.dump(model_bundle, args.model_output)
    args.report_output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if dataset.missing_paths:
        print(
            f"AVISO: se omitieron {len(dataset.missing_paths)} imágenes; "
            "las métricas son preliminares y no evalúan los umbrales finales.",
            file=sys.stderr,
        )
    if dataset.conflicting_duplicate_groups:
        print(
            "AVISO: se detectaron grupos de imágenes idénticas con etiquetas "
            f"distintas ({dataset.conflicting_duplicate_groups}); se conservan "
            "y se mantienen juntos en las particiones.",
            file=sys.stderr,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Modelo seleccionado y guardado en: {args.model_output}")
    print(f"Reporte guardado en: {args.report_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
