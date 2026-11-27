import csv
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class GridLocation:
    row: str
    column: str
    block: str | None = None

    @property
    def label(self) -> str:
        parts = []
        if self.block:
            parts.append(f"Bloque {self.block}")
        parts.extend((f"Fila {self.row}", f"Columna {self.column}"))
        return " / ".join(parts)

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)


def load_grid_locations(path: Path) -> dict[str, GridLocation]:
    location_path = path.expanduser().resolve()
    if not location_path.is_file():
        raise FileNotFoundError(
            f"No se encontró el archivo de ubicaciones: {location_path}"
        )

    with location_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file, delimiter=";")
        if not reader.fieldnames:
            raise ValueError("El CSV de ubicaciones está vacío o no tiene encabezados.")

        headers = [header.strip() if header else "" for header in reader.fieldnames]
        required_headers = {"imagen", "fila", "columna"}
        missing_headers = required_headers - set(headers)
        if missing_headers:
            missing = ", ".join(sorted(missing_headers))
            raise ValueError(
                f"Faltan columnas requeridas en el CSV de ubicaciones: {missing}. "
                "Se esperan encabezados imagen;fila;columna y bloque opcional."
            )
        if len(headers) != len(reader.fieldnames) or len(headers) != len(set(headers)):
            raise ValueError("El CSV de ubicaciones contiene encabezados vacíos o duplicados.")
        reader.fieldnames = headers

        locations: dict[str, GridLocation] = {}
        for line_number, row in enumerate(reader, start=2):
            image = (row.get("imagen") or "").strip().replace("\\", "/")
            if not image:
                raise ValueError(f"Falta el valor imagen en la línea {line_number}.")
            image_path = PurePosixPath(image)
            if image_path.is_absolute() or ".." in image_path.parts:
                raise ValueError(
                    f"La ruta de imagen debe ser relativa y no salir de la carpeta: {image}"
                )
            image_key = image_path.as_posix()
            if image_key in locations:
                raise ValueError(
                    f"Hay más de una ubicación para {image_key} en el CSV."
                )

            grid_row = (row.get("fila") or "").strip()
            grid_column = (row.get("columna") or "").strip()
            if not grid_row or not grid_column:
                raise ValueError(
                    f"Faltan fila o columna para {image_key} en la línea {line_number}."
                )
            block = (row.get("bloque") or "").strip() or None
            locations[image_key] = GridLocation(
                row=grid_row,
                column=grid_column,
                block=block,
            )

    if not locations:
        raise ValueError("El CSV de ubicaciones no contiene filas de datos.")
    return locations
