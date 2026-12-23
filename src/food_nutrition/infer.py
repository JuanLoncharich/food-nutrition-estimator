"""One photo -> foods -> grams -> nutrients, with the combined name-query Model B (plan v2).

Pieces, all light enough for a laptop:
- `suggest`: zero-shot food suggestions. SigLIP 2 compares the photo with the stored name embeddings
  (no training; a preview of the recognition step, not a trained classifier).
- `Estimator.grams`: Model B (runs/combined/final_s0) on tokens of the pretrained ConvNeXt-T DINOv3.
  Foods are given by *name*, any name: each one is encoded with the SigLIP 2 text model and appended to
  the stored name table, so the model is asked about exactly the words given.
- Nutrients per gram: `food_table.Lookup` over every generic Smart24Food food (Argentine tables, 1,000+
  foods, synonyms) and the Nutrition5k ingredients, with 2 alternatives shown; the invisible part (oil,
  salt...) gets the Nutrition5k train average.
- The user can correct each food (`parse_food`): a count ("3 huevos fritos": count x grams of one unit
  from the table), grams they weighed ("150 g de huevo"), another table food for the nutrients
  ("tostadas @ Pan de molde con salvado (rodaja)") or their own nutrients per 100 g
  ("brownie proteico [kcal=350 prot=25 grasa=15 carb=30 unidad=60]"). The model is still asked about
  every food, and its grams are kept for reference.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from food_nutrition.food_table import Lookup
from food_nutrition.scale import Plate, canonical_crop
from food_nutrition.model_a import backbones
from food_nutrition.model_a.data import crop_resize_4x3
from food_nutrition.model_b import combined as C
from food_nutrition.model_b.text_queries import build_text_targets, encode, siglip
from food_nutrition.model_b.train import Config, make_model
from food_nutrition.model_b.data import hidden_density

# Without absent-food training: the §3.10 model (runs/combined_v2/final_neg_s0) said 0 g to half the
# foods present in real phone photos (bitácora §3.13)
RUN = Path("runs/combined/final_s0")
NUTR = ["kcal", "fat_g", "carb_g", "protein_g"]


def open_photo(path: str | Path) -> Image.Image:
    """Phone photos store their rotation in EXIF; apply it so the model sees the plate upright."""
    return ImageOps.exif_transpose(Image.open(path))


def nutrient_table() -> pd.DataFrame:
    """Per stored (canonical) name: nutrients per gram (kcal, fat, carb, protein)."""
    return C.nutrient_rows()


# keys accepted in [...] (per 100 g, as on a label), and their place in NUTR
CUSTOM_KEYS = {"kcal": 0, "grasa": 1, "grasas": 1, "fat": 1, "carb": 2, "carbs": 2, "carbohidratos": 2, "hc": 2,
               "prot": 3, "proteina": 3, "proteína": 3, "proteinas": 3, "proteínas": 3, "protein": 3}


@dataclass
class FoodSpec:
    name: str
    count: float | None = None             # "3 huevos fritos"
    grams: float | None = None             # "150 g de huevo"
    pick: str | None = None                # "... @ <table food>"
    per_100g: np.ndarray | None = None     # "... [kcal=.. grasa=.. carb=.. prot=..]" (NaN where not given)
    unit_g: float | None = None            # "... [unidad=60]"


def parse_food(text: str) -> FoodSpec:
    t, per_100g, unit = text.strip(), None, None
    if m := re.search(r"\[(.*?)\]\s*$", t):
        t = t[: m.start()].strip()
        for key, val in re.findall(r"([^\s=]+)\s*=\s*([\d.,]+)", m.group(1).lower()):
            v = float(val.replace(",", "."))
            if key in ("unidad", "u", "unit"):
                unit = v
            elif key in CUSTOM_KEYS:
                per_100g = np.full(len(NUTR), np.nan) if per_100g is None else per_100g
                per_100g[CUSTOM_KEYS[key]] = v
            else:
                raise ValueError(f"unknown key '{key}' in '{text}': use kcal, grasa, carb, prot, unidad")
    pick = None
    if "@" in t:
        t, pick = (x.strip() for x in t.split("@", 1))
    count = grams = None
    if m := re.match(r"^(\d+(?:[.,]\d+)?)\s*(?:g|gr|grs|gramos)\b\.?\s*(?:de\s+)?(.+)$", t, re.I):
        grams, t = float(m[1].replace(",", ".")), m[2]
    elif m := re.match(r"^(\d+(?:[.,]\d+)?)\s*(?:x\s+)?(.+)$", t, re.I):
        count, t = float(m[1].replace(",", ".")), m[2]
    return FoodSpec(t.strip(), count, grams, pick, per_100g, unit)


@dataclass
class Item:
    query: str
    grams: float
    nutrients_from: str
    per_g: np.ndarray  # kcal, fat, carb, protein per gram
    alternatives: tuple[str, ...] = ()
    grams_from: str = "model"
    model_grams: float = float("nan")  # what the model said, even when the user's grams are used

    def totals(self) -> np.ndarray:
        return self.grams * np.nan_to_num(self.per_g)


class Estimator:
    def __init__(self, run: Path = RUN, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(run / "best.pt", map_location="cpu")
        self.cfg = Config(**ckpt["config"])
        self.grid = tuple(ckpt["grid_hw"])
        self.state = ckpt["model"]
        # the checkpoint's text table (canonical names, plus name variants for v2 models)
        self.T = torch.from_numpy(np.load(ckpt.get("text_table", "data/cache/text_siglip2_n5k_atlas.npy")))
        self.table = nutrient_table()
        self.lookup = Lookup()
        self.backbone = backbones.create("convnext_tiny_dinov3", pretrained=True).to(self.device).eval()
        mean, std = backbones.norm_stats(self.backbone)
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
        n5k_tr = build_text_targets("train")
        self.hidden_per_g = hidden_density(n5k_tr)

    @torch.no_grad()
    def tokens(self, img: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255
        x = ((x - self.mean) / self.std).to(self.device)
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            f = self.backbone.forward_features(x)
        # the model was trained on tokens cached as float16
        return f.flatten(2).transpose(1, 2).half().float()

    @torch.no_grad()
    def grams(self, photo: Image.Image, foods: list[str | FoodSpec], plate: Plate | None = None) -> tuple[list[Item], float]:
        """Grams of each named food (with the user's corrections, see `parse_food`), plus grams of the
        invisible part (HIDDEN). With `plate` (where it is and its real size) the photo is first put at
        the scale the model was trained on (`scale.canonical_crop`); without it, the plain centre crop."""
        specs = [f if isinstance(f, FoodSpec) else parse_food(f) for f in foods]
        foods = [s.name for s in specs]
        q_emb = torch.from_numpy(encode(foods))
        T_ext = torch.cat([self.T, q_emb])
        model = make_model(self.cfg, 0, 768, self.grid, T_ext)
        state = dict(self.state)
        state["query_text"] = T_ext
        model.load_state_dict(state)
        model = model.to(self.device).eval()
        n = len(self.T)
        q = torch.tensor([[n + i for i in range(len(foods))] + [len(T_ext)]], device=self.device)
        img = canonical_crop(photo, plate) if plate is not None else crop_resize_4x3(photo)
        g = model(self.tokens(img), torch.zeros(0, device=self.device), q)[0].float().cpu().numpy()

        items = []
        for i, (food, sp) in enumerate(zip(foods, specs)):
            m = self.lookup.match(food, 3, q_emb[i].numpy())
            row = self.lookup.find(sp.pick) if sp.pick else m.iloc[0]
            if sp.per_100g is not None:
                per_g, source, unit = sp.per_100g / 100, "your values", sp.unit_g
            else:
                per_g, source = row[NUTR].to_numpy(float), f"{row.food} ({row.source})"
                unit = sp.unit_g or row.unit_g
            alts = tuple(f"{r.food} ({r.source})" for r in m.itertuples() if f"{r.food} ({r.source})" != source)[:2]
            grams, how = float(g[i]), "model"
            if sp.grams is not None:
                grams, how = sp.grams, f"you ({g[i]:.0f} by the model)"
            elif sp.count is not None and unit and unit == unit:  # not NaN
                grams, how = sp.count * float(unit), f"{sp.count:g} x {float(unit):g} g ({g[i]:.0f} by the model)"
            elif sp.count is not None:
                how = "model (no unit weight: add [unidad=<g>])"
            items.append(Item(food, grams, source, per_g, alts, how, float(g[i])))
        return items, float(g[-1])

    @torch.no_grad()
    def suggest(self, photo: Image.Image, k: int = 8) -> pd.DataFrame:
        """Zero-shot: stored names most similar to the photo (SigLIP 2 image vs text)."""
        model, _, proc = siglip()
        e = model.get_image_features(**proc(images=photo.convert("RGB"), return_tensors="pt").to(model.device))
        e = e.pooler_output if hasattr(e, "pooler_output") else e
        e = torch.nn.functional.normalize(e, dim=-1)[0].float().cpu()
        sim = (self.T[: len(self.table)] @ e).numpy()
        named = self.table[self.table.source.isin(["nutrition5k", "atlas"]) & ~self.table.name.isin(["plate only", "deprecated"])]
        top = named.assign(similarity=sim[named.q.to_numpy()]).nlargest(k, "similarity")
        return top[["name", "source", "similarity"]].reset_index(drop=True)


def report(items: list[Item], hidden_g: float, hidden_per_g: np.ndarray) -> str:
    rows = [(it.query, it.grams, it.grams_from, *it.totals(),
             it.nutrients_from + (f"  [also: {'; '.join(it.alternatives)}]" if it.alternatives else "")) for it in items]
    rows.append(("(invisible: oil, salt...)", hidden_g, "model", *(hidden_g * hidden_per_g), "Nutrition5k average"))
    df = pd.DataFrame(rows, columns=["food", "grams", "grams from", *NUTR, "nutrients from"])
    tot = df[["grams", *NUTR]].sum()
    df.loc[len(df)] = ["TOTAL", *tot.to_numpy()[:1], "", *tot.to_numpy()[1:], ""]
    return df.round(1).to_markdown(index=False)


def to_json(items: list[Item], hidden_g: float, hidden_per_g: np.ndarray) -> str:
    out = [{"food": it.query, "grams": round(it.grams, 1), "grams_from": it.grams_from,
            **dict(zip(NUTR, np.round(it.totals(), 1).tolist())), "nutrients_from": it.nutrients_from,
            "alternatives": list(it.alternatives)} for it in items]
    out.append({"food": "(invisible)", "grams": round(hidden_g, 1),
                **dict(zip(NUTR, np.round(hidden_g * hidden_per_g, 1).tolist()))})
    return json.dumps(out, ensure_ascii=False, indent=1)
