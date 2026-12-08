import cv2 as cv
import numpy as np
import random

random.seed(42)

def create_blur(image):
    """ A simulation of an out-of-focus document image. """
    ksize = random.choice([15, 31, 45])
    return cv.GaussianBlur(image, ksize=(ksize, ksize), sigmaX=0)

def create_low_light(image):
    """ Reduce the image brightness to simulate low-light conditions. """
    alpha = random.uniform(0.1, 0.5)
    return cv.convertScaleAbs(image, alpha=alpha, beta=0)

def create_glare(image):
    """ Simulation of light reflection on the surface of a document. Uses an elliptical mask with a soft transition effect. """
    height, width = image.shape[:2]

    mask = np.zeros((height, width), dtype=np.uint8)

    center = (random.randint(0, width - 1), random.randint(0, height -1))

    axes = (
        random.randint(20, max(20, int(width * 0.13))),
        random.randint(20, max(20, int(height * 0.10)))
    )

    angle = random.randint(0, 360)

    cv.ellipse(
        mask,
        center=center,
        axes=axes,
        angle=angle,
        startAngle=0,
        endAngle=360,
        color=255,
        thickness=-1
    )

    mask = cv.GaussianBlur(
        mask, ksize=(31, 31),
        sigmaX=0
    )

    alpha = (mask.astype(np.float32) / 255.0) * 0.90
    alpha = alpha[:, :, np.newaxis]

    result = (
        image.astype(np.float32) * (1 - alpha)
        + 255 * alpha
    )

    return np.clip(result, 0, 255).astype(np.uint8)