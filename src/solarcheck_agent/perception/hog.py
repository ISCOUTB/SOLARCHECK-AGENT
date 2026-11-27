import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


IMAGE_HEIGHT = 40
IMAGE_WIDTH = 24
PIXELS_PER_CELL = 8
ORIENTATION_BINS = 9


def hog_descriptor(image: np.ndarray) -> np.ndarray:
    grayscale = np.asarray(image, dtype=np.float32)
    if grayscale.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError(
            f"HOG espera una imagen de {IMAGE_WIDTH} x {IMAGE_HEIGHT} píxeles."
        )
    if not np.all(np.isfinite(grayscale)):
        raise ValueError("La imagen contiene valores no finitos.")

    gradient_y, gradient_x = np.gradient(grayscale)
    magnitude = np.hypot(gradient_x, gradient_y)
    orientation = np.mod(
        np.degrees(np.arctan2(gradient_y, gradient_x)),
        180.0,
    )
    bin_position = orientation * (ORIENTATION_BINS / 180.0)
    lower_bin = np.floor(bin_position).astype(np.intp) % ORIENTATION_BINS
    upper_bin = (lower_bin + 1) % ORIENTATION_BINS
    upper_weight = bin_position - np.floor(bin_position)
    lower_weight = 1.0 - upper_weight

    cell_rows = IMAGE_HEIGHT // PIXELS_PER_CELL
    cell_columns = IMAGE_WIDTH // PIXELS_PER_CELL
    cells = np.zeros(
        (cell_rows, cell_columns, ORIENTATION_BINS),
        dtype=np.float32,
    )
    for orientation_bin in range(ORIENTATION_BINS):
        contributions = (
            magnitude
            * lower_weight
            * (lower_bin == orientation_bin)
            + magnitude
            * upper_weight
            * (upper_bin == orientation_bin)
        )
        cells[:, :, orientation_bin] = contributions.reshape(
            cell_rows,
            PIXELS_PER_CELL,
            cell_columns,
            PIXELS_PER_CELL,
        ).sum(axis=(1, 3))

    blocks = np.stack(
        (
            cells[:-1, :-1],
            cells[:-1, 1:],
            cells[1:, :-1],
            cells[1:, 1:],
        ),
        axis=-2,
    ).reshape(-1, 4 * ORIENTATION_BINS)
    blocks /= np.sqrt(np.sum(blocks**2, axis=1, keepdims=True) + 1e-8)
    np.clip(blocks, 0.0, 0.2, out=blocks)
    blocks /= np.sqrt(np.sum(blocks**2, axis=1, keepdims=True) + 1e-8)
    return blocks.reshape(-1)


class HOGTransformer(TransformerMixin, BaseEstimator):
    def fit(self, features: np.ndarray, labels: np.ndarray | None = None):
        self._validate_features(features)
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        matrix = self._validate_features(features)
        images = matrix.reshape(-1, IMAGE_HEIGHT, IMAGE_WIDTH)
        return np.stack([hog_descriptor(image) for image in images])

    @staticmethod
    def _validate_features(features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float32)
        expected_size = IMAGE_HEIGHT * IMAGE_WIDTH
        if matrix.ndim != 2 or matrix.shape[1] != expected_size:
            raise ValueError(
                f"HOG espera una matriz con {expected_size} píxeles por imagen."
            )
        return matrix
