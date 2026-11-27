import tempfile
import unittest
from pathlib import Path

from solarcheck_agent.recommendation.locations import load_grid_locations


class GridLocationTests(unittest.TestCase):
    def test_loads_grid_cells_and_optional_blocks(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "locations.csv"
            path.write_text(
                "imagen;fila;columna;bloque\n"
                "subcarpeta\\modulo-1.jpg;A;4;Norte\n"
                "modulo-2.jpg;B;5;\n",
                encoding="utf-8",
            )

            locations = load_grid_locations(path)

        self.assertEqual(
            locations["subcarpeta/modulo-1.jpg"].label,
            "Bloque Norte / Fila A / Columna 4",
        )
        self.assertIsNone(locations["modulo-2.jpg"].block)

    def test_rejects_duplicate_image_locations(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "locations.csv"
            path.write_text(
                "imagen;fila;columna\n"
                "modulo.jpg;A;1\n"
                "modulo.jpg;B;2\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "más de una ubicación"):
                load_grid_locations(path)

    def test_rejects_paths_that_escape_the_image_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "locations.csv"
            path.write_text(
                "imagen;fila;columna\n"
                "../otro/modulo.jpg;A;1\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "debe ser relativa"):
                load_grid_locations(path)


if __name__ == "__main__":
    unittest.main()
