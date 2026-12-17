"""Images + multi-hot targets for Model A."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

OVERHEAD = Path("data/raw/nutrition5k/imagery/realsense_overhead")
PROC = Path("data/processed")
# Native frames are 640x480 (4:3). 448x336 keeps the ratio and is a multiple of DINOv2's 14 px patch.
IMG_HW = (336, 448)


def split_ids(split: str) -> list[str]:
    return Path(f"data/splits/{split}_ids.txt").read_text().split()


def load_classes() -> pd.DataFrame:
    return pd.read_csv("data/classes.csv")


def load_targets(split: str) -> tuple[list[str], np.ndarray]:
    """(dish_ids, Y) with Y[i, c] = 1 if class c is visible in dish i (see food_nutrition.labels)."""
    ids = split_ids(split)
    n_classes = len(load_classes())
    labels = pd.read_parquet(PROC / "labels.parquet", columns=["dish_id", "visible", "class_idx"])
    pos = labels[labels.visible & labels.dish_id.isin(ids)]
    row = {d: i for i, d in enumerate(ids)}
    Y = np.zeros((len(ids), n_classes), dtype=np.float32)
    Y[pos.dish_id.map(row).to_numpy(), pos.class_idx.astype(int).to_numpy()] = 1.0
    return ids, Y


def eval_transform(mean, std) -> T.Compose:
    return T.Compose([
        T.ToImage(), T.Resize(IMG_HW, antialias=True),
        T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std),
    ])


class DishImages(Dataset):
    """Overhead RGB of each dish, its index, and (optionally) its multi-hot target."""

    def __init__(self, dish_ids: list[str], transform, targets: np.ndarray | None = None):
        self.ids, self.transform, self.targets = dish_ids, transform, targets

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        img = self.transform(Image.open(OVERHEAD / self.ids[i] / "rgb.png").convert("RGB"))
        y = torch.from_numpy(self.targets[i]) if self.targets is not None else torch.empty(0)
        return img, y, i
