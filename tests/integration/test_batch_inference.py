import csv
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from solarcheck_agent.perception.batch import predict_directory


class BatchInferenceTests(unittest.TestCase):
    def create_model(self, model_path: Path) -> None:
        classifier = Pipeline([("classifier", DummyClassifier(strategy="prior"))])
        classifier.fit(
            np.zeros((10, 960), dtype=np.float32),
            np.array(["No-Anomaly"] * 9 + ["Cell"]),
        )
        joblib.dump(
            {
                "classifier": classifier,
                "healthy_class": "No-Anomaly",
                "anomaly_score": "1 - P(No-Anomaly)",
                "anomaly_threshold": 0.05,
            },
            model_path,
        )

    def test_writes_ranked_predictions_and_review_recommendations(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "incoming"
            input_dir.mkdir()
            Image.new("L", (48, 80), color=32).save(input_dir / "b.jpg")
            Image.new("L", (240, 400), color=200).save(input_dir / "a.png")
            Image.new("RGB", (120, 200), color=(200, 80, 20)).save(
                input_dir / "c.png"
            )

            model_path = root / "model.joblib"
            self.create_model(model_path)
            output_path = root / "report.json"

            report = predict_directory(input_dir, model_path, output_path)
            persisted = json.loads(output_path.read_text(encoding="utf-8"))
            csv_path = output_path.with_suffix(".csv")
            with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
                csv_rows = list(csv.DictReader(csv_file, delimiter=";"))

        self.assertEqual(report["images_processed"], 3)
        self.assertEqual(report["images_for_review"], 3)
        self.assertEqual(report["routine_cases"], 0)
        self.assertFalse(report["locations_available"])
        self.assertEqual(report["csv_report"], "report.csv")
        self.assertEqual(len(csv_rows), 3)
        self.assertEqual(csv_rows[0]["Orden"], "1")
        self.assertTrue(csv_rows[0]["ID predicción"])
        self.assertEqual(csv_rows[0]["Versión modelo"], "model")
        self.assertEqual(csv_rows[0]["Resultado de campo"], "Pendiente")
        self.assertEqual(csv_rows[0]["Clase confirmada"], "")
        self.assertEqual(csv_rows[0]["Prioridad de inspección"], "Prioritaria")
        self.assertEqual(csv_rows[0]["Referencia provisional"], "a")
        self.assertEqual(
            [item["image"] for item in persisted["results"]],
            ["a.png", "b.jpg", "c.png"],
        )
        self.assertTrue(persisted["results"][0]["requires_review"])
        self.assertTrue(persisted["results"][0]["prediction_id"])
        self.assertEqual(persisted["model_version"], "model")
        self.assertEqual(persisted["results"][0]["predicted_class"], "Cell")
        self.assertEqual(
            persisted["results"][0]["input_image"]["original_width_px"],
            240,
        )
        self.assertTrue(persisted["results"][0]["input_image"]["resized_to_model_input"])
        rgb_result = next(item for item in persisted["results"] if item["image"] == "c.png")
        self.assertEqual(rgb_result["input_image"]["source_mode"], "RGB")
        self.assertEqual(
            rgb_result["input_image"]["grayscale_conversion"],
            "RGB to luminance",
        )
        self.assertFalse(persisted["real_world_validation"])

    def test_accepts_a_single_image_path(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_path = root / "single-module.jpg"
            Image.new("L", (24, 40), color=32).save(image_path)
            model_path = root / "model.joblib"
            self.create_model(model_path)
            output_path = root / "single-report.json"

            report = predict_directory(image_path, model_path, output_path)

            self.assertEqual(report["input_type"], "single_image")
            self.assertEqual(report["input_source"], "single-module.jpg")
            self.assertEqual(report["images_processed"], 1)
            self.assertEqual(report["results"][0]["image"], "single-module.jpg")

    def test_empty_directory_error_explains_which_images_to_copy(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            empty_directory = Path(temporary_directory)

            with self.assertRaisesRegex(ValueError, "Copia al menos una imagen"):
                predict_directory(
                    empty_directory,
                    empty_directory / "missing-model.joblib",
                    empty_directory / "report.json",
                )

    def test_missing_input_path_error_is_actionable(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_path = Path(temporary_directory) / "missing"

            with self.assertRaisesRegex(FileNotFoundError, "Comprueba la ruta"):
                predict_directory(
                    missing_path,
                    missing_path / "model.joblib",
                    missing_path / "report.json",
                )

    def test_attaches_grid_locations_to_json_and_om_csv(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "incoming"
            input_dir.mkdir()
            Image.new("L", (24, 40), color=32).save(input_dir / "module-1.jpg")
            Image.new("L", (24, 40), color=64).save(input_dir / "module-2.jpg")
            model_path = root / "model.joblib"
            self.create_model(model_path)
            locations_path = root / "locations.csv"
            locations_path.write_text(
                "imagen;fila;columna;bloque\n"
                "module-1.jpg;A;4;Norte\n",
                encoding="utf-8",
            )
            output_path = root / "report.json"

            report = predict_directory(
                input_dir,
                model_path,
                output_path,
                locations_path=locations_path,
            )
            persisted = json.loads(output_path.read_text(encoding="utf-8"))
            with output_path.with_suffix(".csv").open(
                encoding="utf-8-sig",
                newline="",
            ) as csv_file:
                csv_rows = list(csv.DictReader(csv_file, delimiter=";"))

        self.assertTrue(report["locations_available"])
        self.assertEqual(report["images_with_location"], 1)
        self.assertEqual(report["images_without_location"], 1)
        self.assertEqual(report["unmatched_location_records"], 0)
        self.assertFalse(report["route_generated"])
        located = next(
            result for result in persisted["results"]
            if result["image"] == "module-1.jpg"
        )
        self.assertEqual(
            located["location"],
            {"row": "A", "column": "4", "block": "Norte"},
        )
        csv_located = next(row for row in csv_rows if row["Imagen"] == "module-1.jpg")
        self.assertEqual(
            csv_located["Ubicación"],
            "Bloque Norte / Fila A / Columna 4",
        )
        self.assertEqual(csv_located["Bloque"], "Norte")


if __name__ == "__main__":
    unittest.main()
