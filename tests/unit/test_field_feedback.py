import csv
import tempfile
import unittest
from pathlib import Path

from solarcheck_agent.evaluation.field_feedback import evaluate_feedback_files


class FieldFeedbackTests(unittest.TestCase):
    def write_feedback(self, path: Path, rows: list[dict[str, str]]) -> None:
        fields = [
            "ID predicción",
            "Versión modelo",
            "Requiere revisión",
            "Clase sugerida",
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
        alert: str,
        result: str,
        predicted_class: str = "Cell",
        confirmed_class: str = "Cell",
        version: str = "cnn-v1",
    ) -> dict[str, str]:
        return {
            "ID predicción": prediction_id,
            "Versión modelo": version,
            "Requiere revisión": alert,
            "Clase sugerida": predicted_class,
            "Resultado de campo": result,
            "Clase confirmada": confirmed_class,
        }

    def test_computes_field_metrics_and_separates_pending_feedback(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "feedback.csv"
            self.write_feedback(
                csv_path,
                [
                    self.row("tp", "Sí", "Anomalía"),
                    self.row("fn", "No", "Anomalía", confirmed_class="Hot-Spot"),
                    self.row(
                        "fp",
                        "Sí",
                        "Sin anomalía",
                        confirmed_class="No-Anomaly",
                    ),
                    self.row(
                        "tn",
                        "No",
                        "Sin anomalía",
                        predicted_class="No-Anomaly",
                        confirmed_class="No-Anomaly",
                    ),
                    self.row("pending", "Sí", "Pendiente"),
                    self.row("uncertain", "No", "No concluyente"),
                ],
            )

            report = evaluate_feedback_files([csv_path])

        self.assertEqual(report["status"], "evaluated")
        self.assertEqual(
            report["counts"],
            {
                "predictions": 6,
                "reviewed": 4,
                "pending": 1,
                "inconclusive": 1,
            },
        )
        metrics = report["metrics_by_model_version"]["cnn-v1"]
        self.assertEqual(metrics["binary"]["true_positive"], 1)
        self.assertEqual(metrics["binary"]["false_positive"], 1)
        self.assertEqual(metrics["binary"]["false_negative"], 1)
        self.assertEqual(metrics["binary"]["true_negative"], 1)
        self.assertEqual(metrics["binary"]["precision"], 0.5)
        self.assertEqual(metrics["binary"]["recall"], 0.5)
        self.assertEqual(metrics["counts"]["pending"], 1)
        self.assertEqual(metrics["multiclass"]["labeled_samples"], 4)

    def test_rejects_unknown_field_result(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "feedback.csv"
            self.write_feedback(
                csv_path,
                [self.row("invalid", "Sí", "Tal vez")],
            )

            with self.assertRaisesRegex(ValueError, "Resultado de campo inválido"):
                evaluate_feedback_files([csv_path])

    def test_reports_versions_with_only_pending_feedback_without_metrics(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "feedback.csv"
            self.write_feedback(
                csv_path,
                [
                    self.row(
                        "pending",
                        "Sí",
                        "Pendiente",
                        version="cnn-v2",
                    )
                ],
            )

            report = evaluate_feedback_files([csv_path])

        self.assertEqual(report["status"], "no_labeled_feedback")
        version_report = report["metrics_by_model_version"]["cnn-v2"]
        self.assertEqual(version_report["counts"]["pending"], 1)
        self.assertIsNone(version_report["binary"])
        self.assertIsNone(version_report["multiclass"])

    def test_rejects_duplicate_prediction_ids_across_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            first = Path(temporary_directory) / "first.csv"
            second = Path(temporary_directory) / "second.csv"
            duplicate = self.row("same-id", "Sí", "Anomalía")
            self.write_feedback(first, [duplicate])
            self.write_feedback(second, [duplicate])

            with self.assertRaisesRegex(ValueError, "ID de predicción duplicado"):
                evaluate_feedback_files([first, second])


if __name__ == "__main__":
    unittest.main()
