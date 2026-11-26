from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


IMAGE_SIZE = (24, 40)


def preprocess_image(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as image:
        grayscale = image.convert("L")
        if grayscale.size != IMAGE_SIZE:
            raise ValueError(
                f"Resolución inesperada en {image_path}: {grayscale.size}; "
                f"se esperaba {IMAGE_SIZE}."
            )
        return np.asarray(grayscale, dtype=np.float32).reshape(-1) / 255.0


def preprocess_real_image(
    image_path: Path,
) -> tuple[np.ndarray, dict[str, object]]:
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source)
        original_size = image.size
        original_mode = image.mode
        grayscale = image.convert("L")
        resized = grayscale.size != IMAGE_SIZE
        if resized:
            grayscale = grayscale.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)

        features = np.asarray(grayscale, dtype=np.float32).reshape(-1) / 255.0

    return features, {
        "original_width_px": int(original_size[0]),
        "original_height_px": int(original_size[1]),
        "source_mode": original_mode,
        "resized_to_model_input": resized,
        "grayscale_conversion": (
            "RGB to luminance"
            if original_mode not in {"1", "L", "I", "I;16", "F"}
            else None
        ),
    }
