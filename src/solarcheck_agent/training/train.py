import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

from solarcheck_agent.data.dataset import load_dataset
from solarcheck_agent.training.baseline import train_baseline


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Entrena una línea base de clasificación para imágenes solares."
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--model-output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "models" / "baseline_logistic.joblib",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "reports" / "baseline_report.json",
    )
    args = parser.parse_args(argv)

    dataset = load_dataset(args.data_dir, allow_missing=args.allow_missing)
    model, report = train_baseline(
        dataset.features,
        dataset.labels,
        random_state=args.seed,
    )
    try:
        dataset_directory = str(args.data_dir.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        dataset_directory = args.data_dir.name
    report["dataset"] = {
        "directory": dataset_directory,
        "metadata_records": dataset.metadata_records,
        "images_loaded": len(dataset.labels),
        "missing_images": len(dataset.missing_paths),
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
        else "full_dataset_baseline"
    )
    report["final_success_assessment"] = "pending_model_comparison"

    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    model_bundle = {
        "classifier": model,
        "healthy_class": "No-Anomaly",
        "anomaly_score": report["binary_decision"]["score"],
        "anomaly_threshold": report["binary_decision"]["threshold"],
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
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Modelo guardado en: {args.model_output}")
    print(f"Reporte guardado en: {args.report_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
