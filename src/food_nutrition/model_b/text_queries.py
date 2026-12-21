"""Model B asked by ingredient *name*: queries are text embeddings instead of learned class vectors.

Every visible ingredient of a dish becomes a query (no 95-class vocabulary, no `other`): its
name goes through a text encoder (SigLIP 2) once, offline, and the resulting vector is what the
model receives. A food never seen in training can then still be asked about, through its name.

Query indices: 0..n-1 = the ingredients of data/ingredients_vocab.csv (row order), n = GENERIC
("food", also used for the unnamed `deprecated` ingredient), n+1 = HIDDEN (invisible part).
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from food_nutrition.labels import UNKNOWN_FOOD
from food_nutrition.model_b.data import PortionTargets, split_labels, targets_from_queries

CACHE = Path("data/cache")
TEXT_MODEL = "google/siglip2-base-patch16-224"  # Apache 2.0
GENERIC = "food"


def vocab() -> pd.DataFrame:
    return pd.read_csv("data/ingredients_vocab.csv")


def generic_idx() -> int:
    return len(vocab())


def hidden_idx() -> int:
    return len(vocab()) + 1


@functools.cache
def siglip(device: str | None = None):
    """(SigLIP 2 model, tokenizer, image processor), loaded once per process, on GPU if there is one."""
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(TEXT_MODEL).eval().to(device)
    return model, AutoTokenizer.from_pretrained(TEXT_MODEL), AutoImageProcessor.from_pretrained(TEXT_MODEL)


@torch.no_grad()
def encode(texts: list[str]) -> np.ndarray:
    """L2-normalized SigLIP 2 text embeddings, (len(texts), 768)."""
    model, tok, _ = siglip()
    out = []
    for s in range(0, len(texts), 128):
        x = tok(texts[s:s + 128], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        e = model.get_text_features(**x.to(model.device))
        e = e.pooler_output if hasattr(e, "pooler_output") else e
        out.append(torch.nn.functional.normalize(e, dim=-1))
    return torch.cat(out).float().cpu().numpy()


def text_embeddings() -> np.ndarray:
    """(n + 1, 768): every vocabulary name, then GENERIC. Cached."""
    path = CACHE / "text_siglip2_vocab.npy"
    if not path.exists():
        np.save(path, encode(vocab().name.tolist() + [GENERIC]))
    return np.load(path)


def build_text_targets(split: str, drop: frozenset[int] = frozenset(),
                       keep: frozenset[tuple[str, int]] = frozenset()) -> PortionTargets:
    """Queries = visible ingredients by vocabulary index (+ HIDDEN for the invisible part).
    `drop`: ingredient indices removed from the targets (held out from training: the model is
    never asked about them; the food stays in the photo, unlabelled).
    `keep`: (dish_id, ingredient index) pairs exempt from `drop` (a few labelled examples)."""
    v = vocab()
    row = dict(zip(v.id, range(len(v))))
    lab = split_labels(split)
    q = lab.ingr_id.map(row)
    assert q.notna().all(), "ingredient missing from the vocabulary"
    q = q.astype(int).where(~lab.ingr_name.isin(UNKNOWN_FOOD), generic_idx()).where(lab.visible, hidden_idx())
    lab = lab.assign(q=q)
    kept = pd.Series([(d, q) in keep for d, q in zip(lab.dish_id, lab.q)], index=lab.index, dtype=bool)
    lab = lab[~lab.q.isin(drop) | kept]
    return targets_from_queries(split, lab, hidden_idx())
