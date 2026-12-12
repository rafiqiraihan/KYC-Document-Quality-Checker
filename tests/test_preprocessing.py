
from pathlib import Path

import pytest
import torch

from app.preprocessing import preprocess_image, InvalidImageError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_IMAGE_DIR = PROJECT_ROOT / "dataset" / "processed" / "test"


def test_preprocess_valid_image():
    image_path = next(TEST_IMAGE_DIR.glob("*/*.png"))
    image_bytes = image_path.read_bytes()

    image_tensor = preprocess_image(image_bytes)

    assert image_tensor.shape == (1, 3, 224, 224)
    assert image_tensor.dtype == torch.float32
    assert image_tensor.is_floating_point()
    assert torch.isfinite(image_tensor).all()


def test_preprocess_empty_image():
    with pytest.raises(InvalidImageError):
        preprocess_image(b"")


def test_preprocess_invalid_image():
    invalid_bytes = b"This is not an image"

    with pytest.raises(InvalidImageError):
        preprocess_image(invalid_bytes)
