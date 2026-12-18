"""Nutrition5k + Smart24Food Atlas in one Model B training set, with name (text) queries.

One text table for both: rows 0..n-1 are the Nutrition5k ingredient names, n is GENERIC ("food"),
then the atlas food names (Spanish), and HIDDEN = len(table). Nutrition5k targets come from
`text_queries.build_text_targets` (whose HIDDEN is n+1) and are remapped to the shared HIDDEN.
An atlas photo has one query (its food) plus HIDDEN with 0 g.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from food_nutrition import atlas
from food_nutrition.model_a.data import split_ids
from food_nutrition.model_b.data import PortionDataset, PortionTargets
from food_nutrition.model_b.text_queries import build_text_targets, encode, generic_idx, text_embeddings

CACHE = Path("data/cache")


def atlas_names() -> list[str]:
    return sorted(atlas.portions().food.unique())


def text_table() -> np.ndarray:
    """(n + 1 + n_atlas, 768): Nutrition5k names, GENERIC, atlas names. Cached."""
    path = CACHE / "text_siglip2_n5k_atlas.npy"
    names = atlas_names()
    if path.exists():
        T = np.load(path)
        if len(T) == generic_idx() + 1 + len(names):
            return T
    T = np.concatenate([text_embeddings(), encode(names)])
    np.save(path, T)
    return T


def hidden_idx() -> int:
    return generic_idx() + 1 + len(atlas_names())


def pad(t: PortionTargets, Q: int) -> PortionTargets:
    n, q = t.q_idx.shape
    if q == Q:
        return t
    extra = Q - q
    return dataclasses.replace(
        t, q_idx=np.pad(t.q_idx, ((0, 0), (0, extra)), constant_values=-1),
        grams=np.pad(t.grams, ((0, 0), (0, extra))), density=np.pad(t.density, ((0, 0), (0, extra), (0, 0))))


def n5k_targets(split: str, Q: int) -> PortionTargets:
    t = build_text_targets(split)
    q = np.where(t.q_idx == generic_idx() + 1, hidden_idx(), t.q_idx)
    return pad(dataclasses.replace(t, q_idx=q), Q)


def atlas_targets(split: str, Q: int) -> PortionTargets:
    ids = split_ids(split)
    p = atlas.portions().set_index("image").loc[ids]
    row = {name: generic_idx() + 1 + i for i, name in enumerate(atlas_names())}
    N = len(ids)
    q = np.full((N, Q), -1, dtype=np.int64)
    q[:, 0] = p.food.map(row).to_numpy()
    q[:, 1] = hidden_idx()
    grams = np.zeros((N, Q), dtype=np.float32)
    grams[:, 0] = p.grams.to_numpy(np.float32)
    dens = np.zeros((N, Q, 4), dtype=np.float32)
    dens[:, 0] = p[atlas.NUTRIENTS].fillna(0).to_numpy(np.float32)
    totals = np.concatenate([grams[:, :1], grams[:, :1] * dens[:, 0]], axis=1)
    return PortionTargets(ids, q, grams, dens, totals.astype(np.float32))


def concat_targets(ts: list[PortionTargets]) -> PortionTargets:
    return PortionTargets(sum((t.dish_ids for t in ts), []), np.concatenate([t.q_idx for t in ts]),
                          np.concatenate([t.grams for t in ts]), np.concatenate([t.density for t in ts]),
                          np.concatenate([t.dish_totals for t in ts]))


class ConcatPortionDataset(Dataset):
    """Several PortionDatasets (each with its own token cache and flip variants) seen as one;
    the returned index is global, so `predict(..., q_override)` works on the concatenation."""

    def __init__(self, parts: list[PortionDataset]):
        self.parts = parts
        self.t = concat_targets([p.t for p in parts])
        self.feats = parts[0].feats  # fit() only reads the token dimension
        self.offsets = np.cumsum([0] + [len(p) for p in parts])

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def __getitem__(self, i: int):
        k = int(np.searchsorted(self.offsets, i, side="right") - 1)
        *rest, _ = self.parts[k][i - self.offsets[k]]
        return (*rest, i)


def source_slices(ds: ConcatPortionDataset) -> list[slice]:
    return [slice(int(a), int(b)) for a, b in zip(ds.offsets[:-1], ds.offsets[1:])]


def text_table_tensor() -> torch.Tensor:
    return torch.from_numpy(text_table())


def names_frame() -> pd.DataFrame:
    """Every query index with its name and source, for reading predictions later."""
    from food_nutrition.model_b.text_queries import vocab

    n5k = vocab().name.tolist()
    rows = [(i, n, "nutrition5k") for i, n in enumerate(n5k)] + [(generic_idx(), "food", "generic")]
    rows += [(generic_idx() + 1 + i, n, "atlas") for i, n in enumerate(atlas_names())] + [(hidden_idx(), "HIDDEN", "hidden")]
    return pd.DataFrame(rows, columns=["q", "name", "source"])
