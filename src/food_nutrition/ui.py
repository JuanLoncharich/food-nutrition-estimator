"""The photo app's logic, apart from the server and page (food_nutrition/web) so it can be tested alone.

- `spec_from_row`: one row of the food list (name, count, weighed grams, table food, own nutrients)
  -> `infer.FoodSpec`, built directly (no text parsing).
- `grams_source`: where a food's grams come from, in Spanish (model, count x unit, weighed).
- `next_plate_id` / `save_plate`: add a weighed plate to the own set (docs/SET_PROPIO.md) without
  overwriting anything.
"""

from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from food_nutrition.infer import FoodSpec, Item

AUTO = "(automática: la mejor coincidencia)"
TAGS = ("arriba", "45")
CSV_HEADER = ["plato", "comida", "gramos", "notas"]
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def _num(x) -> float | None:
    """A number from a form field: None when empty, NaN or not positive."""
    if x is None or (isinstance(x, str) and not x.strip()):
        return None
    v = float(str(x).replace(",", ".")) if isinstance(x, str) else float(x)
    return v if v == v and v > 0 else None


def spec_from_row(name: str, count=None, grams=None, pick: str | None = None, kcal=None, fat=None, carb=None,
                  prot=None, unit_g=None) -> FoodSpec | None:
    """None for an empty row. Own nutrients are per 100 g; a nutrient left empty counts as 0 (NaN)."""
    name = (name or "").strip()
    if not name:
        return None
    own = [_num(v) for v in (kcal, fat, carb, prot)]
    per_100g = np.array([np.nan if v is None else v for v in own]) if any(v is not None for v in own) else None
    pick = pick.strip() if pick and pick.strip() and pick != AUTO else None
    return FoodSpec(name, _num(count), _num(grams), pick, per_100g, _num(unit_g))



def grams_source(spec: FoodSpec, item: Item) -> str:
    if item.grams_from.startswith("you"):
        return "pesado"
    if spec.count is not None and not item.grams_from.startswith("model"):
        return f"cantidad × unidad ({item.grams_from.split(' (')[0]})"
    if spec.count is not None:
        return "modelo (sin peso por unidad: cargalo en nutrientes propios)"
    return "modelo"



def is_portrait(photo: Image.Image) -> bool:
    return photo.height > photo.width


def all_weighed(specs: list[FoodSpec]) -> bool:
    return bool(specs) and all(s.grams is not None for s in specs)


def next_plate_id(own: Path) -> str:
    """Next free pNNN, looking at both the CSV and the photos (a plate may have photos and no rows yet)."""
    used = [int(m[1]) for p in (own / "fotos").glob("p*") if (m := re.match(r"p(\d+)", p.stem))]
    if (own / "pesadas.csv").exists():
        used += [int(m[1]) for p in pd.read_csv(own / "pesadas.csv", dtype=str).plato.dropna()
                 if (m := re.match(r"p(\d+)$", p.strip()))]
    return f"p{max(used, default=0) + 1:03d}"


def save_plate(photo_path: str | Path, specs: list[FoodSpec], tag: str, own: Path = Path("data/own"),
               notes: list[str] | None = None) -> tuple[str, Path]:
    """Copy the photo to <own>/fotos/<plate>_<tag>.jpg and append one row per food to <own>/pesadas.csv
    (created with its header if missing). Never overwrites: a new plate id every time."""
    if tag not in TAGS:
        raise ValueError(f"tag must be one of {TAGS}")
    if not all_weighed(specs):
        raise ValueError("every food needs its weighed grams")
    plate = next_plate_id(own)
    dest = own / "fotos" / f"{plate}_{tag}.jpg"
    if dest.exists():  # next_plate_id looks at the photos, so this is only a safety net
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = Path(photo_path)
    with Image.open(src) as im:
        is_jpeg = im.format == "JPEG"
    if is_jpeg:
        shutil.copyfile(src, dest)  # as it came: EXIF rotation included (open_photo applies it)
    else:
        from food_nutrition.infer import open_photo

        open_photo(src).convert("RGB").save(dest, quality=95)
    path = own / "pesadas.csv"
    new = not path.exists()
    notes = notes or [""] * len(specs)
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(CSV_HEADER)
        for s, n in zip(specs, notes):
            w.writerow([plate, s.name, f"{s.grams:g}", n])
    return plate, dest


def notes_for(spec: FoodSpec) -> str:
    """What the user said besides the grams, kept in the CSV's `notas`."""
    parts = []
    if spec.count is not None:
        parts.append(f"cantidad={spec.count:g}")
    if spec.pick:
        parts.append(f"tabla={spec.pick}")
    if spec.per_100g is not None:
        parts.append("nutrientes propios")
    return "; ".join(parts)
