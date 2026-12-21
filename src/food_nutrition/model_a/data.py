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



def crop_resize_4x3(im: Image.Image) -> np.ndarray:
    """Any photo -> RGB uint8 at IMG_HW: transparency onto white, center crop to 4:3, resize."""
    if im.mode in ("P", "RGBA", "LA"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    im = im.convert("RGB")
    h, w = IMG_HW
    target = w / h
    if im.width / im.height > target:  # too wide: crop the sides
        cw = int(round(im.height * target))
        x0 = (im.width - cw) // 2
        im = im.crop((x0, 0, x0 + cw, im.height))
    else:  # too tall: crop top and bottom
        ch = int(round(im.width / target))
        y0 = (im.height - ch) // 2
        im = im.crop((0, y0, im.width, y0 + ch))
    return np.array(im.resize((w, h), Image.Resampling.BILINEAR, reducing_gap=None))

def cached_images(split: str) -> np.ndarray:
    """All images of a split resized to IMG_HW, as a uint8 (N, H, W, 3) memmap.

    Built once (~0.5 GB per 1k images) so training epochs don't re-decode 640x480 PNGs.
    Row order = split_ids(split).
    """
    path = Path(f"data/cache/{split}_{IMG_HW[0]}x{IMG_HW[1]}.npy")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        ids = split_ids(split)
        arr = np.lib.format.open_memmap(path.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8,
                                        shape=(len(ids), *IMG_HW, 3))
        for i, d in enumerate(ids):
            img = Image.open(OVERHEAD / d / "rgb.png").convert("RGB")
            arr[i] = np.asarray(img.resize(IMG_HW[::-1], Image.Resampling.BILINEAR, reducing_gap=None))
        arr.flush()
        del arr
        path.with_suffix(".tmp.npy").rename(path)
    return np.load(path, mmap_mode="r")


def train_transform(mean, std) -> T.Compose:
    """Augmentations that keep the labels true for an overhead photo.

    Flips (h, v, both = 180° rotation) keep the 4:3 shape; 90° turns would not. Mild affine
    and brightness/contrast only: no crops that could cut an ingredient out, and no hue shift
    (colour separates tomato from red pepper).
    """
    return T.Compose([
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std),
    ])


def cached_eval_transform(mean, std) -> T.Compose:
    return T.Compose([T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)])


class CachedDishImages(Dataset):
    """Like DishImages but reads the pre-resized uint8 cache (see cached_images)."""

    def __init__(self, split: str, transform, targets: np.ndarray):
        self.split, self.transform, self.targets = split, transform, targets
        self.images = None  # opened lazily so each DataLoader worker gets its own memmap

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, i: int):
        if self.images is None:
            self.images = cached_images(self.split)
        img = torch.from_numpy(np.array(self.images[i])).permute(2, 0, 1)  # copy: the memmap is read-only
        return self.transform(T.functional.to_image(img)), torch.from_numpy(self.targets[i]), i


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
