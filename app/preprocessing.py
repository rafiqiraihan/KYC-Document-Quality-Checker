from io import BytesIO
import torch
from PIL import Image, UnidentifiedImageError
from src.data.transforms import get_transform

class InvalidImageError(ValueError):
    """Raised when uploaded image cannot be decoded or processed."""

def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """
    Decode and preprocess uploaded image.

    Args:
        image_bytes: Raw imag bytes.

    Returns:
        Tensor with shape [1, 3, 224, 224].
    """

    # Validate input
    if not isinstance(image_bytes, bytes):
        raise TypeError("Image input must be bytes.")

    if not image_bytes:
        raise InvalidImageError("Upload image is empty.")

    # Decode image
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image.load()

            # Convert image to RGB
            image = image.convert("RGB")

    except(
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ) as error:
        raise InvalidImageError(
            "Invalid or unsupported image file."
        ) from error

    # Apply shared preprocessing pipeline
    transform = get_transform()

    image_tensor = transform(image)

    # Add batch dimension
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor