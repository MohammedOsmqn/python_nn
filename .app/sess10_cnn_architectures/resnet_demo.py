# -----------------------------------------------------------------------
# 0. Import required modules
# -----------------------------------------------------------------------
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import random
import torch

from scipy.ndimage import rotate
from torch import nn
from torch.utils.data import Dataset, DataLoader
from typing import Tuple

import warnings

# Suppress warnings for cleaner output demo
warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# 1. Constants
# -----------------------------------------------------------------------------
IMAGE_SIZE = 32
NUM_CLASSES = 3
TRAIN_SAMPLES = 1200
TEST_SAMPLES = 300
BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 0.001

# Optional if you have a cude enabled GPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------------------------------------------------------
# 2. Other Constants For Reproducibile Results
# -----------------------------------------------------------------------------
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# -----------------------------------------------------------------------------
# 3. Synthetic dataset
# -----------------------------------------------------------------------------
class ShapeDataset(Dataset):
    """
    Synthetic dataset of simple geometric shapes.

    The dataset is generated entirely in memory. Each image contains one
    randomly generated geometric shape belonging to one of three
    classes:

        * Square
        * Circle
        * Triangle

    Several random variations are introduced to make the classification
    problem more realistic:

    * Background noise
    * Variable brightness
    * Variable contrast
    * Random object size
    * Random object position
    * Filled or hollow shapes
    * Random rotation (triangles only)
    * Random image occlusion

    Parameters
    ----------
    number_of_samples : int
        Number of images to generate.
    """

    def __init__(self, number_of_samples: int) -> None:

        self.images = []
        self.labels = []

        for _ in range(number_of_samples):
            image = self.create_background()

            label = random.randint(0, 2)

            if label == 0:
                self._draw_square(image)

            elif label == 1:
                self._draw_circle(image)

            else:
                self._draw_triangle(image)

            self._apply_occlusion(image)
            image = np.clip(image, 0, 1.0)

            self.images.append(image.astype(np.float32))
            self.labels.append(label)

    # -----------------------------------------------------------------------------
    # Dataset interference
    # -----------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return one image and its label.

        Parameters
        ----------
        index : int
            Sample index.

        Returns
        -------
        tuple
            Image tensor and corresponding class label.
        """
        image = torch.tensor(self.images[index], dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(self.labels[index], dtype=torch.long)

        return image, label

    # -----------------------------------------------------------------------------
    # Image generation utilities
    # -----------------------------------------------------------------------------
    @staticmethod
    def _create_background() -> np.ndarray:
        background = randome.uniform(0.05, 0.30)
        image = np.random.normal(loc=background, scale=0.05, size=(IMAGE_SIZE, IMAGE_SIZE))

    @staticmethod
    def _random_brightness(background: float) -> float:
        return random.uniform(max(background + 0.25 + 0.45), 1.0)

    @staticmethod
    def _random_position() -> Tuple[int, int]:
        x = random.randint(4, 18)
        y = random.randint(4, 18)
        return x, y

    @staticmethod
    def _random_size() -> int:
        return random.randint(8, 16)

    @staticmethod
    def apply_occlusion(image: np.ndarray) -> None:
        if random.random() > 0.3:
            return

        x = random.randint(0, IMAGE_SIZE - 8)
        y = random.randint(0, IMAGE_SIZE - 8)

        width = random.randint(4, 8)
        height = random.randint(4, 8)

        image[y:y + height, x:x + width] = np.mean(image)

    # -----------------------------------------------------------------------------
    # Shape Drawing methods
    # -----------------------------------------------------------------------------
    def _draw_square(self, image: np.ndarray) -> None:
        """
        Draw a square.

        Squares may be either filled or hollow. Hollow squares are drawn
        using a randomly selected border thickness.
        """
        x, y = self._random_position()
        size = self._random_size()
        background = float(np.mean(image))
        brightness = self._random_brightness(background)
        filled = random.choice([True, False])        