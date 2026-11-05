import numpy as np
import torch

from torch.utils.data import Dataset

from .preprocessing import preprocess_image
from .patches import extract_patches


class MedMNISTPatchDataset(Dataset):

    def __init__(self, medmnist_dataset):

        self.dataset = medmnist_dataset

    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, idx):

        image, label = self.dataset[idx]

        image = preprocess_image(image)

        patches = extract_patches(image)

        label = int(
            np.asarray(label).reshape(-1)[0]
        )

        return {
            "image": torch.tensor(
                image,
                dtype=torch.float32
            ),

            "patches": torch.tensor(
                patches,
                dtype=torch.float32
            ),

            "label": torch.tensor(
                label,
                dtype=torch.long
            ),

            "index": torch.tensor(
                idx,
                dtype=torch.long
            )
        }