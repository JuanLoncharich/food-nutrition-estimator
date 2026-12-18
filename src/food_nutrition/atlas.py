"""Smart24Food Atlas photos as Model B training data (CC BY 4.0 original material; see README).

One sample per unique photo: the food on the plate (or bowl, cup, unit), asked for by its Spanish name, and its
exact weight. Photos shared by several foods (one empanada photo for 11 fillings) are used once, under
the first food name. Dropped: branded products (not relicensed), packaged "Unidad/pote" shots, and
spoon/ladle cut-outs (3-7x wider than tall, low resolution, no plate: at 336x448 the food is a few pixels).

Photos are 2880x1840 (about 3:2), shot at 45 degrees with cutlery at the sides. They are center-cropped
to 4:3 (the cutlery stays in frame) and resized to Model A's 336x448, so they share the image cache
format of Nutrition5k (`model_a.data.cached_images`): data/cache/<split>_336x448.npy with ids in
data/splits/<split>_ids.txt, where an id is the photo file name.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from food_nutrition.model_a.data import IMG_HW

ROOT = Path("data/raw/smart24food/app_assets/images")
TABLE = Path("data/processed/smart24food_portions.parquet")  # built by scripts/explore_smart24food.py
NUTRIENTS = ["kcal_per_g", "fat_per_g", "carb_per_g", "protein_per_g"]  # same order as model_b.data
HELD_OUT_FRAC, SEED = 0.15, 42


def portions() -> pd.DataFrame:
    p = pd.read_parquet(TABLE)
    keep = ~p.branded & (p.utensil != "Unidad/pote") & ~p.utensil.str.startswith(("Cuchara", "Cucharón")) & p.exists
    return p[keep].reset_index(drop=True)


def split_by_food(p: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(train, held-out) photo ids; whole foods are held out, so no portion series is split."""
    foods = np.sort(p.food_id.unique())
    held = set(np.random.default_rng(SEED).choice(foods, int(round(HELD_OUT_FRAC * len(foods))), replace=False))
    return p[~p.food_id.isin(held)].image.tolist(), p[p.food_id.isin(held)].image.tolist()


def load_photo(name: str) -> np.ndarray:
    """RGB uint8 at IMG_HW: transparency onto white, center crop to 4:3, resize."""
    im = Image.open(ROOT / name)
    if im.mode in ("P", "RGBA", "LA"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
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
    return np.asarray(im.resize((w, h), Image.Resampling.BILINEAR, reducing_gap=None))


def write_split(split: str, ids: list[str]) -> None:
    """Split id file + image cache in the Nutrition5k format (skipped if present)."""
    Path("data/splits").mkdir(parents=True, exist_ok=True)
    Path(f"data/splits/{split}_ids.txt").write_text("\n".join(ids) + "\n")
    path = Path(f"data/cache/{split}_{IMG_HW[0]}x{IMG_HW[1]}.npy")
    if path.exists():
        return
    arr = np.lib.format.open_memmap(path.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8, shape=(len(ids), *IMG_HW, 3))
    for i, name in enumerate(ids):
        arr[i] = load_photo(name)
    arr.flush()
    del arr
    path.with_suffix(".tmp.npy").rename(path)
