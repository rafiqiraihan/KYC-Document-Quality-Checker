
from torchvision import transforms

# Configuration

IMAGE_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class ResizeWithPadding:
    """
    Resize image while preserving aspect ratio.
    Fill remaining area with black padding.
    """

    def __init__(self, size: int):
        self.size = size

    def __call__(self, image):

        width, height = image.size

        max_dimension = max(width, height)

        scale = self.size / max_dimension

        new_width = int(width * scale)
        new_height = int(height * scale)

        image = transforms.functional.resize(
            image,
            (new_height, new_width)
        )

        pad_left = (self.size - new_width) // 2
        pad_right = self.size - new_width - pad_left

        pad_top = (self.size - new_height) // 2
        pad_bottom = self.size - new_height - pad_top

        image = transforms.functional.pad(
            image,
            (pad_left, pad_top, pad_right, pad_bottom),
            fill=0
        )

        return image


def get_transform():
    """
    Shared preprocessing pipeline for training and inference.
    """

    return transforms.Compose([
        ResizeWithPadding(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])
