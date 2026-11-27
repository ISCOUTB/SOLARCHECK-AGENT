from contextlib import contextmanager

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from torch import nn
from torch.nn import functional as F


IMAGE_HEIGHT = 40
IMAGE_WIDTH = 24


class _SolarCNN(nn.Module):
    def __init__(self, class_count: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 10 * 6, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, class_count),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


class _ResidualBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(
                input_channels,
                output_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(),
            nn.Conv2d(
                output_channels,
                output_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(output_channels),
        )
        self.shortcut = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Sequential(
                nn.Conv2d(input_channels, output_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(output_channels),
            )
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return F.relu(self.layers(images) + self.shortcut(images))


class _ResidualSolarCNN(nn.Module):
    def __init__(self, class_count: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            _ResidualBlock(24, 24),
            nn.MaxPool2d(2),
            _ResidualBlock(24, 48),
            nn.MaxPool2d(2),
            _ResidualBlock(48, 64),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 10 * 6, 96),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(96, class_count),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


class CNNClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        epochs: int = 12,
        batch_size: int = 128,
        learning_rate: float = 1e-3,
        random_state: int = 42,
        cpu_threads: int = 4,
        augmentation: bool = False,
        class_weight_power: float = 1.0,
        architecture: str = "small",
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.cpu_threads = cpu_threads
        self.augmentation = augmentation
        self.class_weight_power = class_weight_power
        self.architecture = architecture

    def fit(self, features: np.ndarray, labels: np.ndarray):
        matrix = self._validate_features(features)
        targets = np.asarray(labels)
        if targets.ndim != 1 or len(targets) != len(matrix):
            raise ValueError("Se requiere una etiqueta por cada imagen.")
        if len(targets) == 0:
            raise ValueError("No se puede entrenar con un conjunto vacío.")
        if self.epochs < 1 or self.batch_size < 1 or self.cpu_threads < 1:
            raise ValueError("epochs, batch_size y cpu_threads deben ser positivos.")
        if not 0.0 <= self.class_weight_power <= 1.0:
            raise ValueError("class_weight_power debe estar entre 0 y 1.")
        if self.architecture not in {"small", "residual"}:
            raise ValueError("architecture debe ser 'small' o 'residual'.")

        self.classes_, encoded_targets = np.unique(targets, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("Se necesitan al menos dos clases para entrenar.")

        torch.manual_seed(self.random_state)
        inputs = torch.from_numpy(
            matrix.reshape(-1, 1, IMAGE_HEIGHT, IMAGE_WIDTH)
        )
        encoded = torch.from_numpy(encoded_targets.astype(np.int64))
        class_counts = np.bincount(encoded_targets, minlength=len(self.classes_))
        class_weights_array = np.power(
            class_counts.astype(np.float32),
            -self.class_weight_power,
        )
        class_weights_array /= class_weights_array.mean()
        class_weights = torch.from_numpy(class_weights_array)
        network = (
            _ResidualSolarCNN
            if self.architecture == "residual"
            else _SolarCNN
        )
        self.network_ = network(len(self.classes_))
        optimizer = torch.optim.AdamW(
            self.network_.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.epochs,
        )
        loss_function = nn.CrossEntropyLoss(weight=class_weights)
        generator = torch.Generator().manual_seed(self.random_state)

        with _limited_cpu_threads(self.cpu_threads):
            for _ in range(self.epochs):
                self.network_.train()
                permutation = torch.randperm(len(inputs), generator=generator)
                for batch_indices in permutation.split(self.batch_size):
                    batch = inputs[batch_indices]
                    if self.augmentation:
                        batch = _augment_batch(batch, generator)
                    optimizer.zero_grad()
                    logits = self.network_(batch)
                    loss = loss_function(logits, encoded[batch_indices])
                    loss.backward()
                    optimizer.step()
                scheduler.step()

        self.n_features_in_ = matrix.shape[1]
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        matrix = self._validate_features(features)
        if not hasattr(self, "network_"):
            raise ValueError("El clasificador CNN aún no está entrenado.")

        probabilities: list[np.ndarray] = []
        with _limited_cpu_threads(self.cpu_threads):
            self.network_.eval()
            with torch.no_grad():
                for start in range(0, len(matrix), self.batch_size):
                    batch = matrix[start : start + self.batch_size]
                    inputs = torch.from_numpy(
                        batch.reshape(-1, 1, IMAGE_HEIGHT, IMAGE_WIDTH)
                    )
                    logits = self.network_(inputs)
                    probabilities.append(
                        torch.softmax(logits, dim=1).cpu().numpy()
                    )
        if not probabilities:
            return np.empty((0, len(self.classes_)), dtype=np.float32)
        return np.concatenate(probabilities, axis=0)

    def predict(self, features: np.ndarray) -> np.ndarray:
        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]

    @staticmethod
    def _validate_features(features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float32)
        expected_size = IMAGE_HEIGHT * IMAGE_WIDTH
        if matrix.ndim != 2 or matrix.shape[1] != expected_size:
            raise ValueError(
                f"La CNN espera una matriz con {expected_size} píxeles por imagen."
            )
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Las imágenes contienen valores no finitos.")
        return matrix


@contextmanager
def _limited_cpu_threads(thread_count: int):
    previous_thread_count = torch.get_num_threads()
    if previous_thread_count != thread_count:
        torch.set_num_threads(thread_count)
    try:
        yield
    finally:
        if previous_thread_count != thread_count:
            torch.set_num_threads(previous_thread_count)


def _augment_batch(
    images: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    batch_size = len(images)
    angles = (torch.rand(batch_size, generator=generator) - 0.5) * (np.pi / 18)
    scales = 0.9 + 0.2 * torch.rand(batch_size, generator=generator)
    translate_x = (torch.rand(batch_size, generator=generator) - 0.5) * 0.12
    translate_y = (torch.rand(batch_size, generator=generator) - 0.5) * 0.10
    cosine = torch.cos(angles) * scales
    sine = torch.sin(angles) * scales
    theta = torch.zeros((batch_size, 2, 3), dtype=images.dtype)
    theta[:, 0, 0] = cosine
    theta[:, 0, 1] = -sine
    theta[:, 0, 2] = translate_x
    theta[:, 1, 0] = sine
    theta[:, 1, 1] = cosine
    theta[:, 1, 2] = translate_y
    grid = F.affine_grid(theta, images.size(), align_corners=False)
    augmented = F.grid_sample(
        images,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )

    flip_mask = torch.rand(batch_size, generator=generator) < 0.5
    flipped = torch.flip(augmented, dims=(3,))
    augmented = torch.where(flip_mask[:, None, None, None], flipped, augmented)
    intensity = 0.9 + 0.2 * torch.rand(
        (batch_size, 1, 1, 1),
        generator=generator,
    )
    offset = (torch.rand((batch_size, 1, 1, 1), generator=generator) - 0.5) * 0.04
    noise = torch.randn(augmented.shape, generator=generator) * 0.01
    return (augmented * intensity + offset + noise).clamp(0.0, 1.0)


def build_cnn(
    random_state: int = 42,
    epochs: int = 12,
    augmentation: bool = False,
    class_weight_power: float = 1.0,
    architecture: str = "small",
) -> Pipeline:
    return Pipeline(
        [
            (
                "cnn",
                CNNClassifier(
                    epochs=epochs,
                    random_state=random_state,
                    augmentation=augmentation,
                    class_weight_power=class_weight_power,
                    architecture=architecture,
                ),
            )
        ]
    )
