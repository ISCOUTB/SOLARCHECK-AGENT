import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from solarcheck_agent.data.dataset import load_dataset
from solarcheck_agent.perception.preprocessing import preprocess_image


class LoadDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.dataset_dir = Path(self.temporary_directory.name)
        (self.dataset_dir / "images").mkdir()
        metadata = {
            "1": {
                "image_filepath": "images/1.jpg",
                "anomaly_class": "No-Anomaly",
            },
            "2": {
                "image_filepath": "images/2.jpg",
                "anomaly_class": "Cell",
            },
        }
        (self.dataset_dir / "module_metadata.json").write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )
        Image.new("L", (24, 40), color=32).save(self.dataset_dir / "images" / "1.jpg")

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_missing_images_fail_unless_explicitly_allowed(self):
        with self.assertRaisesRegex(FileNotFoundError, "Faltan 1 imágenes"):
            load_dataset(self.dataset_dir)

        loaded = load_dataset(self.dataset_dir, allow_missing=True)
        self.assertEqual(loaded.features.shape, (1, 960))
        self.assertEqual(loaded.labels.tolist(), ["No-Anomaly"])
        self.assertEqual(loaded.groups.shape, (1,))
        self.assertEqual(loaded.exact_duplicate_groups, 0)
        self.assertEqual(loaded.conflicting_duplicate_groups, 0)
        self.assertEqual(loaded.metadata_records, 2)
        self.assertEqual(loaded.missing_paths, ("images/2.jpg",))

    def test_rejects_image_paths_outside_dataset(self):
        metadata_path = self.dataset_dir / "module_metadata.json"
        metadata_path.write_text(
            json.dumps(
                {
                    "1": {
                        "image_filepath": "../outside.jpg",
                        "anomaly_class": "Cell",
                    }
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "sale del directorio"):
            load_dataset(self.dataset_dir, allow_missing=True)

    def test_counts_exact_duplicates_and_conflicting_labels(self):
        image_bytes = (self.dataset_dir / "images" / "1.jpg").read_bytes()
        (self.dataset_dir / "images" / "2.jpg").write_bytes(image_bytes)

        loaded = load_dataset(self.dataset_dir)

        self.assertEqual(loaded.exact_duplicate_groups, 1)
        self.assertEqual(loaded.conflicting_duplicate_groups, 1)
        self.assertEqual(loaded.groups[0], loaded.groups[1])

    def test_preprocessing_rejects_wrong_image_dimensions(self):
        image_path = self.dataset_dir / "wrong-size.jpg"
        Image.new("L", (40, 24), color=32).save(image_path)
        with self.assertRaisesRegex(ValueError, "se esperaba"):
            preprocess_image(image_path)


if __name__ == "__main__":
    unittest.main()
