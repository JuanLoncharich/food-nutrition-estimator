"""One photo -> foods -> grams -> nutrients, with the combined name-query Model B (plan v2).

Pieces, all light enough for a laptop:
- `suggest`: zero-shot food suggestions. SigLIP 2 compares the photo with the stored name embeddings
  (no training; a preview of the recognition step, not a trained classifier).
- `Estimator.grams`: Model B (runs/combined/final_s0) on tokens of the pretrained ConvNeXt-T DINOv3.
  Foods are given by *name*, any name: each one is encoded with the SigLIP 2 text model and appended to
  the stored name table, so the model is asked about exactly the words given.
- Nutrients per gram come from the closest stored name (atlas names: Argentine tables via Smart24Food;
  Nutrition5k names: its ingredient table); the invisible part (oil, salt...) gets the Nutrition5k train
  average.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from food_nutrition import atlas
from food_nutrition.model_a import backbones
from food_nutrition.model_a.data import crop_resize_4x3
from food_nutrition.model_b import combined as C
from food_nutrition.model_b.text_queries import TEXT_MODEL, build_text_targets, encode, vocab
from food_nutrition.model_b.train import Config, make_model
from food_nutrition.model_b.data import hidden_density

# absent-food training (bitácora §3.10); falls back to the first combined model
RUN = Path("runs/combined_v2/final_neg_s0") if Path("runs/combined_v2/final_neg_s0/best.pt").exists() else Path("runs/combined/final_s0")
NUTR = ["kcal", "fat_g", "carb_g", "protein_g"]


def open_photo(path: str | Path) -> Image.Image:
    """Phone photos store their rotation in EXIF; apply it so the model sees the plate upright."""
    return ImageOps.exif_transpose(Image.open(path))


def nutrient_table() -> pd.DataFrame:
    """Per stored (canonical) name: nutrients per gram (kcal, fat, carb, protein)."""
    return C.nutrient_rows()


def words(text: str) -> set[str]:
    return {w for w in text.lower().replace(",", " ").replace("/", " ").split() if len(w) >= 3}


@dataclass
class Item:
    query: str
    grams: float
    nutrients_from: str
    per_g: np.ndarray  # kcal, fat, carb, protein per gram
    alternatives: tuple[str, ...] = ()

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
        self.backbone = backbones.create("convnext_tiny_dinov3", pretrained=True).to(self.device).eval()
        mean, std = backbones.norm_stats(self.backbone)
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
        n5k_tr = build_text_targets("train")
        self.hidden_per_g = hidden_density(n5k_tr)
        self._siglip = None

    @torch.no_grad()
    def tokens(self, img: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255
        x = ((x - self.mean) / self.std).to(self.device)
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            f = self.backbone.forward_features(x)
        # the model was trained on tokens cached as float16
        return f.flatten(2).transpose(1, 2).half().float()

    @torch.no_grad()
    def grams(self, photo: Image.Image, foods: list[str]) -> tuple[list[Item], float]:
        """Grams of each named food, plus grams of the invisible part (HIDDEN)."""
        q_emb = torch.from_numpy(encode(foods))
        T_ext = torch.cat([self.T, q_emb])
        model = make_model(self.cfg, 0, 768, self.grid, T_ext)
        state = dict(self.state)
        state["query_text"] = T_ext
        model.load_state_dict(state)
        model = model.to(self.device).eval()
        n = len(self.T)
        q = torch.tensor([[n + i for i in range(len(foods))] + [len(T_ext)]], device=self.device)
        g = model(self.tokens(crop_resize_4x3(photo)), torch.zeros(0, device=self.device), q)[0].float().cpu().numpy()

        known = self.table[self.table.kcal.notna() & ~self.table.name.isin(C.NOT_FOOD)]
        sims = (q_emb @ self.T[: len(self.table)].T).numpy()[:, known.q.to_numpy()]
        items = []
        for i, food in enumerate(foods):
            # text similarity, plus a bonus for words in common (short names match long ones)
            qw = words(food)
            bonus = np.array([len(qw & words(n)) / max(len(qw), 1) for n in known.name])
            order = np.argsort(-(sims[i] + 0.1 * bonus))[:3]
            best = known.iloc[order[0]]
            alts = tuple(f"{known.iloc[k]['name']} ({known.iloc[k].source})" for k in order[1:])
            items.append(Item(food, float(g[i]), f"{best['name']} ({best.source})", best[NUTR].to_numpy(float), alts))
        return items, float(g[-1])

    @torch.no_grad()
    def suggest(self, photo: Image.Image, k: int = 8) -> pd.DataFrame:
        """Zero-shot: stored names most similar to the photo (SigLIP 2 image vs text)."""
        if self._siglip is None:
            from transformers import AutoImageProcessor, AutoModel

            self._siglip = (AutoModel.from_pretrained(TEXT_MODEL).eval(), AutoImageProcessor.from_pretrained(TEXT_MODEL))
        model, proc = self._siglip
        e = model.get_image_features(**proc(images=photo.convert("RGB"), return_tensors="pt"))
        e = e.pooler_output if hasattr(e, "pooler_output") else e
        e = torch.nn.functional.normalize(e, dim=-1)[0]
        sim = (self.T[: len(self.table)] @ e).numpy()
        named = self.table[self.table.source.isin(["nutrition5k", "atlas"]) & ~self.table.name.isin(["plate only", "deprecated"])]
        top = named.assign(similarity=sim[named.q.to_numpy()]).nlargest(k, "similarity")
        return top[["name", "source", "similarity"]].reset_index(drop=True)


def report(items: list[Item], hidden_g: float, hidden_per_g: np.ndarray) -> str:
    rows = [(it.query, it.grams, *it.totals(), it.nutrients_from + (f"  [also: {'; '.join(it.alternatives)}]" if it.alternatives else ""))
            for it in items]
    rows.append(("(invisible: oil, salt...)", hidden_g, *(hidden_g * hidden_per_g), "Nutrition5k average"))
    df = pd.DataFrame(rows, columns=["food", "grams", *NUTR, "nutrients from"])
    tot = df[["grams", *NUTR]].sum()
    df.loc[len(df)] = ["TOTAL", *tot.to_numpy(), ""]
    return df.round(1).to_markdown(index=False)


def to_json(items: list[Item], hidden_g: float, hidden_per_g: np.ndarray) -> str:
    out = [{"food": it.query, "grams": round(it.grams, 1), **dict(zip(NUTR, np.round(it.totals(), 1).tolist())),
            "nutrients_from": it.nutrients_from} for it in items]
    out.append({"food": "(invisible)", "grams": round(hidden_g, 1),
                **dict(zip(NUTR, np.round(hidden_g * hidden_per_g, 1).tolist()))})
    return json.dumps(out, ensure_ascii=False, indent=1)
