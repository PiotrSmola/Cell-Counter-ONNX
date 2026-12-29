from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from preprocessing import (INPUT_HEIGHT, INPUT_WIDTH, normalize_target,
                           resize_gray, to_model_input)

IMAGES_DIR = Path("data/raw/BBBC005_v1_images")
SPLITS_CSV = Path("data/splits.csv")


def load_split(split):
    table = pd.read_csv(SPLITS_CSV)
    return table[table["split"] == split].reset_index(drop=True)


def augment(gray, brightness):
    # bez wycinania, bo zmieniłoby liczbę komórek
    if torch.rand(1).item() < 0.5:
        gray = np.flip(gray, axis=1)
    if torch.rand(1).item() < 0.5:
        gray = np.flip(gray, axis=0)
    if brightness > 0:
        factor = 1.0 + brightness * (2.0 * torch.rand(1).item() - 1.0)
        gray = np.clip(gray * factor, 0, 255)
    return gray


class CellDataset(Dataset):
    def __init__(self, split, height=INPUT_HEIGHT, width=INPUT_WIDTH,
                 training=False, brightness=0.0):
        self.table = load_split(split)
        self.height = height
        self.width = width
        self.training = training
        self.brightness = brightness

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        row = self.table.iloc[index]
        with Image.open(IMAGES_DIR / row["file"]) as image:
            gray = resize_gray(image, self.height, self.width)
        if self.training:
            gray = augment(gray, self.brightness)
        x = torch.from_numpy(to_model_input(gray))
        y = torch.tensor(normalize_target(row["count"]), dtype=torch.float32)
        return x, y
