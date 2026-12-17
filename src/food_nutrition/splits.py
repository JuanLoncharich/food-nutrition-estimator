"""Group Nutrition5k "incremental scans" into physical plates, and split by plate.

Nutrition5k scanned many plates incrementally: put one ingredient, scan, add another,
scan again... Every scan gets its own dish_id (= unix timestamp), so one physical plate
appears as a chain of near-identical dishes. Splitting by dish_id would leak those
near-duplicates across train/val; splitting by plate does not.

Heuristic (tuned on the metadata, see reports/splits.md): dishes a -> b (next in time)
belong to the same plate if b was scanned < `max_gap_s` after a and every ingredient of
a is in b with the same grams (within max(1 g, `rel_tol`)), i.e. b = a + more food.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def dish_time(dish_id: str) -> int:
    return int(dish_id.split("_")[1])


def _contained(a: dict[str, float], b: dict[str, float], rel_tol: float) -> bool:
    return all(k in b and abs(b[k] - g) <= max(1.0, rel_tol * g) for k, g in a.items())


def group_incremental_scans(ingrs: pd.DataFrame, max_gap_s: int = 600,
                            rel_tol: float = 0.02) -> pd.Series:
    """Return a Series dish_id -> plate_id (the dish_id of the first scan in the chain)."""
    grams = ingrs.groupby(["dish_id", "ingr_id"]).grams.sum()
    by_dish = {d: g.droplevel(0).to_dict() for d, g in grams.groupby(level=0)}
    ids = sorted(by_dish, key=dish_time)
    plate = {ids[0]: ids[0]}
    for a, b in zip(ids, ids[1:]):
        same = dish_time(b) - dish_time(a) < max_gap_s and _contained(by_dish[a], by_dish[b], rel_tol)
        plate[b] = plate[a] if same else b
    return pd.Series(plate, name="plate_id").rename_axis("dish_id")


def group_split(dish_ids: list[str], plates: pd.Series, frac: float, seed: int) -> tuple[list[str], list[str]]:
    """Move whole plates (shuffled with `seed`) into the held-out set until it has >= frac of dishes."""
    p = plates.loc[dish_ids]
    groups = p.groupby(p).groups  # plate_id -> dish_ids
    order = np.random.default_rng(seed).permutation(sorted(groups))
    held, target = [], frac * len(dish_ids)
    for g in order:
        if len(held) >= target:
            break
        held += list(groups[g])
    held_set = set(held)
    return [d for d in dish_ids if d not in held_set], sorted(held, key=dish_time)
