"""Targets and inputs for Model B.

Per dish, the *queries* are the classes visible in it (Model A's vocabulary) plus one HIDDEN
query that is always present and stands for everything invisible (salt, a drizzle of oil...),
so predicted dish totals are comparable to the full labels.

Per query we keep the true grams and the true nutrient densities (kcal, fat, carb, protein per
gram). Training weighs errors by those densities; evaluation can instead use what the app
would know: the table density for a class, the user's answer for `other` (= true density),
and the train-average density for HIDDEN.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from food_nutrition.model_a.data import load_classes, split_ids

PROC = Path("data/processed")
CACHE = Path("data/cache")
NUTRIENTS = ["kcal", "fat_g", "carb_g", "protein_g"]
# feature-variant index -> flips applied to the image before Model A (see extract script)
FLIPS = {0: (), 1: (-1,), 2: (-2,), 3: (-2, -1)}  # axes of an (..., H, W) array


@dataclass
class PortionTargets:
    dish_ids: list[str]
    q_idx: np.ndarray        # (N, Q) int64 class index per query slot, -1 = padding
    grams: np.ndarray        # (N, Q) float32 true grams per query
    density: np.ndarray      # (N, Q, 4) true nutrients per gram (kcal, fat, carb, protein)
    dish_totals: np.ndarray  # (N, 5) true dish mass + kcal, fat, carb, protein (full labels)

    @property
    def hidden_idx(self) -> int:
        return int(self.q_idx.max())


def split_labels(split: str) -> pd.DataFrame:
    """labels.parquet rows of the dishes of a split (one row per dish ingredient)."""
    lab = pd.read_parquet(PROC / "labels.parquet")
    return lab[lab.dish_id.isin(split_ids(split))]


def build_targets(split: str, max_queries: int | None = None) -> PortionTargets:
    """Queries = Model A classes visible in the dish (rare ones as `other`) + HIDDEN."""
    hidden = len(load_classes())  # HIDDEN query index, after the 96 Model A classes
    lab = split_labels(split)
    lab = lab.assign(q=lab.class_idx.astype("float").fillna(hidden).astype(int))  # invisible -> HIDDEN
    return targets_from_queries(split, lab, hidden, max_queries)


def targets_from_queries(split: str, lab: pd.DataFrame, hidden: int, max_queries: int | None = None) -> PortionTargets:
    """lab: label rows with a query index `q` (hidden = the HIDDEN query). Rows of the same query
    in a dish are summed; HIDDEN is always the last slot, even with 0 g."""
    ids = split_ids(split)
    per_q = lab.groupby(["dish_id", "q"])[["grams", *NUTRIENTS]].sum()
    dishes = pd.read_parquet(PROC / "dishes.parquet").set_index("dish_id").loc[ids]

    Q = max_queries or int(per_q.groupby(level=0).size().max()) + 1
    N = len(ids)
    q_idx = np.full((N, Q), -1, dtype=np.int64)
    grams = np.zeros((N, Q), dtype=np.float32)
    dens = np.zeros((N, Q, 4), dtype=np.float32)
    in_index = set(per_q.index.get_level_values(0))
    for i, d in enumerate(ids):
        rows = per_q.loc[d] if d in in_index else per_q.iloc[:0]
        qs = [q for q in rows.index if q != hidden][: Q - 1]
        slots = qs + [hidden]
        for j, q in enumerate(slots):
            q_idx[i, j] = q
            if q in rows.index:
                r = rows.loc[q]
                grams[i, j] = r.grams
                dens[i, j] = (r[NUTRIENTS] / max(r.grams, 1e-6)).to_numpy()
    totals = dishes[["total_mass_g", "total_kcal", "total_fat_g", "total_carb_g", "total_protein_g"]]
    # np.array(...) copies: pandas 3 (copy-on-write) hands out read-only arrays
    return PortionTargets(ids, q_idx, grams, dens, np.array(totals.to_numpy(np.float32)))


def load_split(split: str, depth_source: str | None, train: bool, targets: PortionTargets | None = None,
               depth_norm: tuple[float, float] | None = None, feats_suffix: str = "") -> "PortionDataset":
    """Dataset over cached Model A tokens (memmap) and a cached depth map (in RAM)."""
    t = targets or build_targets(split)
    feats = np.load(CACHE / f"b_feats_{split}{feats_suffix}.npy", mmap_mode="r")
    depth = np.load(CACHE / f"depth_{depth_source}_{split}.npy") if depth_source else None
    norm = depth_norm or (depth_stats(depth_source) if depth_source else (0.0, 1.0))
    return PortionDataset(split, t, feats, depth, norm, train)


def class_densities() -> np.ndarray:
    """(n_classes, 4) table nutrients per gram for each own class (row of `other` left at 0)."""
    classes = load_classes()
    table = pd.read_parquet(PROC / "ingredients.parquet").set_index("ingr_id")
    cols = ["kcal_per_g", "fat_per_g", "carb_per_g", "protein_per_g"]
    return np.stack([table.loc[i, cols].to_numpy(np.float32) if i in table.index else np.zeros(4, np.float32)
                     for i in classes.ingr_id])


def query_mean_density(t: PortionTargets, q: int) -> np.ndarray:
    """Grams-weighted mean nutrients per gram of query type q (e.g. `other`, HIDDEN) in t."""
    m = t.q_idx == q
    g = t.grams[m]
    return (t.density[m] * g[:, None]).sum(0) / max(g.sum(), 1e-6)


def predicted_queries(probs: np.ndarray, thr: np.ndarray, t: PortionTargets, train: PortionTargets,
                      Q: int) -> tuple[np.ndarray, np.ndarray]:
    """Queries from Model A's predictions instead of the labels (end-to-end evaluation).

    Densities are what the app would use: table density for own classes; for `other` the
    user's answer (the dish's true `other` density) or, if Model A invents an `other` that
    isn't there, the train average; HIDDEN gets the train average.
    """
    hidden, other = t.hidden_idx, t.hidden_idx - 1
    cls_dens = class_densities()
    other_mean, hidden_mean = query_mean_density(train, other), query_mean_density(train, hidden)
    q = np.full((len(probs), Q), -1, dtype=np.int64)
    dens = np.zeros((len(probs), Q, 4), dtype=np.float32)
    for i in range(len(probs)):
        slots = list(np.flatnonzero(probs[i] >= thr)[: Q - 1]) + [hidden]
        for j, c in enumerate(slots):
            q[i, j] = c
            if c == hidden:
                dens[i, j] = hidden_mean
            elif c == other:
                true = t.density[i][t.q_idx[i] == other]
                dens[i, j] = true[0] if len(true) else other_mean
            else:
                dens[i, j] = cls_dens[c]
    return q, dens


def hidden_density(train: PortionTargets) -> np.ndarray:
    """Train-average nutrients per gram of the invisible part (used at inference)."""
    h = train.q_idx == train.hidden_idx
    g = train.grams[h]
    return (train.density[h] * g[:, None]).sum(0) / max(g.sum(), 1e-6)


def depth_stats(source: str) -> tuple[float, float]:
    d = np.load(CACHE / f"depth_{source}_train.npy").astype(np.float32)
    v = d[d > 0]
    return float(v.mean()), float(v.std())


class PortionDataset(Dataset):
    """(image tokens, depth map, targets) per dish.

    Image tokens come from the frozen Model A (cached, one array per flip variant). In training
    a random variant is drawn and the depth map gets the *same* flip, so both stay aligned.
    """

    def __init__(self, split: str, targets: PortionTargets, feats: np.ndarray, depth: np.ndarray | None,
                 depth_norm: tuple[float, float], train: bool):
        self.t, self.feats, self.depth, self.train = targets, feats, depth, train
        self.mu, self.sd = depth_norm
        self.n_variants = feats.shape[0]

    def __len__(self) -> int:
        return len(self.t.dish_ids)

    def __getitem__(self, i: int):
        v = np.random.randint(self.n_variants) if self.train else 0
        tokens = torch.from_numpy(np.array(self.feats[v, i], dtype=np.float32))
        depth = depth_input(self.depth, i, FLIPS[v], self.mu, self.sd)
        return (tokens, depth, torch.from_numpy(self.t.q_idx[i]), torch.from_numpy(self.t.grams[i]),
                torch.from_numpy(self.t.density[i]), torch.from_numpy(self.t.dish_totals[i]), i)


def depth_input(depth: np.ndarray | None, i: int, flips: tuple, mu: float, sd: float) -> torch.Tensor:
    """(2, H, W) [normalized depth, valid mask] of dish i, flipped like its image; empty if no depth."""
    if depth is None:
        return torch.zeros(0)
    d = np.array(depth[i], dtype=np.float32)
    if flips:
        d = np.flip(d, flips).copy()
    valid = (d > 0).astype(np.float32)
    d = np.where(valid > 0, (d - mu) / sd, 0.0).astype(np.float32)
    return torch.from_numpy(np.stack([d, valid]))
