import cv2 as cv
import numpy as np

def create_blur(image):
    """ A simulation of an out-of-focus document image. """
    return cv.GaussianBlur(image, ksize=(15, 15), sigmaX=0)

def create_low_light(image):
    """ Reduce the image brightness to simulate low-light conditions. """
    return cv.convertScaleAbs(image, alpha=0.5, beta=0)

def create_glare(image):
    """ Simulation of light reflection on the surface of a document. Uses an elliptical mask with a soft transition effect. """
    height, width = image.shape[:2]

    mask = np.zeros((height, width), dtype=np.uint8)

    center = (int(width * 0.38), int(height * 0.48))

    axes = (
        max(1, int(width * 0.13)),
        max(1, int(height * 0.10))
    )

    cv.ellipse(
        mask,
        center=center,
        axes=axes,
        angle=-25,
        startAngle=0,
        endAngle=360,
        color=255,
        thickness=-1
    )

    mask = cv.GaussianBlur(
        mask, ksize=(31, 31),
        sigmaX=0
    )

    alpha = (mask.astype(np.float32) / 255.0) * 0.80
    alpha = alpha[:, :, np.newaxis]

    result = (
        image.astype(np.float32) * (1 - alpha)
        + 255 * alpha
    )

    return np.clip(result, 0, 255).astype(np.uint8)