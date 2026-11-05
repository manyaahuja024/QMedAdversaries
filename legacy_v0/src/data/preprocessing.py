import numpy as np


def preprocess_image(image):
    """
    Convert raw grayscale image to float32 [0,1].
    """

    image = np.asarray(image)

    image = image.astype(np.float32)

    image = image / 255.0

    return image