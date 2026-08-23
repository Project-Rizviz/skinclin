from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

try:
    from .labels import QUALITY_LABELS
except ImportError:
    from labels import QUALITY_LABELS


class ImageQualityDataset(Dataset):
    def __init__(self, csv_path: str, transform=None):
        self.csv_path = Path(csv_path)
        self.root_dir = self.csv_path.parent
        self.transform = transform

        self.data = pd.read_csv(self.csv_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        image_path = self.root_dir / row["image_path"]

        image = Image.open(image_path).convert("RGB")

        usability = 1.0 if row["usability"] == "pass" else 0.0

        quality_labels = torch.tensor(
            [float(row[label]) for label in QUALITY_LABELS],
            dtype=torch.float32,
        )

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "usability": torch.tensor(usability, dtype=torch.float32),
            "quality_labels": quality_labels,
            "image_path": str(image_path),
        }