import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from solarcheck_agent.training.field_data import load_field_training_data


class FieldTrainingDataTests(unittest.TestCase):
    def write_feedback(self, path: Path, rows: list[dict[str, str]]) -> None:
        fields = [
            "ID predicción",
            "Imagen",
            "Resultado de campo",
            "Clase confirmada",
        ]
        with path.open("w", encoding="utf-8-sig", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fields, delimiter=";")
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def row(
        prediction_id: str,
        image: str,
        result: str,
        confirmed_class: str,
    ) -> dict[str, str]:
        return {
            "ID predicción": prediction_id,
            "Imagen": image,
            "Resultado de campo": result,
            "Clase confirmada": confirmed_class,
        }

    def test_loads_only_conclusive_images_with_validated_classes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images = root / "incoming"
            images.mkdir()
            Image.new("L", (24, 40), color=32).save(images / "anomaly.jpg")
            Image.new("L", (24, 40), color=64).save(images / "healthy.png")
            feedback_path = root / "feedback.csv"
            self.write_feedback(
                feedback_path,
                [
                    self.row("one", "anomaly.jpg", "Anomalía", "Cell"),
                    self.row("two", "healthy.png", "Sin anomalía", ""),
                    self.row("three", "missing.jpg", "Pendiente", ""),
                ],
            )

            data = load_field_training_data(
                [feedback_path],
                images,
                {"Cell", "No-Anomaly"},
            )

        self.assertEqual(data.features.shape, (2, 960))
        self.assertEqual(data.labels.tolist(), ["Cell", "No-Anomaly"])
        self.assertEqual(data.included_images, 2)
        self.assertEqual(data.pending_images, 1)
        self.assertEqual(data.inconclusive_images, 0)

    def test_rejects_image_paths_outside_the_supplied_root(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images = root / "incoming"
            images.mkdir()
            feedback_path = root / "feedback.csv"
            self.write_feedback(
                feedback_path,
                [self.row("one", "../outside.jpg", "Anomalía", "Cell")],
            )

            with self.assertRaisesRegex(ValueError, "sale del directorio"):
                load_field_training_data(
                    [feedback_path],
                    images,
                    {"Cell", "No-Anomaly"},
                )

    def test_rejects_anomaly_without_confirmed_class(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images = root / "incoming"
            images.mkdir()
            Image.new("L", (24, 40), color=32).save(images / "anomaly.jpg")
            feedback_path = root / "feedback.csv"
            self.write_feedback(
                feedback_path,
                [self.row("one", "anomaly.jpg", "Anomalía", "")],
            )

            with self.assertRaisesRegex(ValueError, "requiere una clase confirmada"):
                load_field_training_data(
                    [feedback_path],
                    images,
                    {"Cell", "No-Anomaly"},
                )


if __name__ == "__main__":
    unittest.main()
