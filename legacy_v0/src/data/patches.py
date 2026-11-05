import numpy as np


IMAGE_SIZE = 28
PATCH_SIZE = 2
PATCH_STRIDE = 2


def extract_patches(image):
    """
    Extract non-overlapping 2x2 patches.

    Returns:
        (196, 4)
    """

    patches = []

    for row in range(
        0,
        IMAGE_SIZE,
        PATCH_STRIDE
    ):

        for col in range(
            0,
            IMAGE_SIZE,
            PATCH_STRIDE
        ):

            patch = image[
                row:row + PATCH_SIZE,
                col:col + PATCH_SIZE
            ]

            patch_vector = np.array([
                patch[0, 0],
                patch[0, 1],
                patch[1, 0],
                patch[1, 1]
            ], dtype=np.float32)

            patches.append(patch_vector)

    return np.stack(patches)


def patches_to_feature_map(features):

    features = np.asarray(features)

    assert features.shape == (196, 4)

    feature_map = features.reshape(
        14,
        14,
        4
    )

    feature_map = np.transpose(
        feature_map,
        (2, 0, 1)
    )

    return feature_map