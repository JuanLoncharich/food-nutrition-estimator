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


# ---------------------------------------------------------------------------------------------
# v2 training: name variants and absent-food (negative) queries (bitácora §3.10)

SYN_DB = Path("data/raw/smart24food/app_assets/data/DB_sMARt24Food.db")
NOT_FOOD = {"plate only", "deprecated", "food"}


def nutrient_rows() -> pd.DataFrame:
    """Per stored name (row of the text table): nutrients per gram (kcal, fat, carb, protein)."""
    from food_nutrition.model_b.text_queries import vocab

    v = vocab().drop_duplicates("name").set_index("name")[["kcal_per_g", "fat_per_g", "carb_per_g", "protein_per_g"]]
    a = atlas.portions().groupby("food")[atlas.NUTRIENTS].mean()
    out = names_frame()
    vals = []
    for name, src in zip(out.name, out.source):
        vals.append(v.loc[name].to_numpy() if src == "nutrition5k" else a.loc[name].to_numpy() if src == "atlas"
                    else np.full(4, np.nan))
    return out.assign(**dict(zip(["kcal", "fat_g", "carb_g", "protein_g"], np.array(vals, dtype=float).T)))


def short_forms(name: str) -> set[str]:
    """Shorter ways to say an atlas name: before the first comma, and its first three words."""
    base = name.split(",")[0].strip()
    out = {base}
    words = base.split()
    if len(words) > 3:
        out.add(" ".join(words[:3]))
    return {s for s in out if s and s != name.strip()}


def name_variants() -> tuple[list[str], dict[int, list[int]]]:
    """Extra names appended after the canonical table, and canonical row -> rows usable for it
    (itself included): other names of the same photo, atlas synonyms (brand-like "Tipo ..." ones
    dropped) and short forms of all of them."""
    import sqlite3

    con = sqlite3.connect(f"file:{SYN_DB}?mode=ro", uri=True)
    syn = pd.read_sql("select a.Nombre food, s.Sinonimo syn from Sinonimos s join Alimentos a using(IdAlimento)", con)
    syn = syn[~syn.syn.str.startswith("Tipo")]
    syn_of = syn.groupby(syn.food.str.strip()).syn.apply(list).to_dict()
    p = atlas.portions()
    canon = {n: generic_idx() + 1 + i for i, n in enumerate(atlas_names())}
    extra: list[str] = []
    row_of: dict[str, int] = {}
    variants: dict[int, list[int]] = {}
    base = len(text_table())
    for food, group in p.groupby("food"):
        names = {food} | {n.strip() for fs in group.foods for n in fs.split(" ; ")}
        names |= {s for n in list(names) for s in syn_of.get(n.strip(), [])}
        names |= {s for n in list(names) for s in short_forms(n)}
        rows = [canon[food]]
        for n in sorted(names - {food}):
            if n not in row_of:
                row_of[n] = base + len(extra)
                extra.append(n)
            rows.append(row_of[n])
        variants[canon[food]] = rows
    return extra, variants


def full_text_table() -> tuple[np.ndarray, dict[int, list[int]]]:
    """Canonical table + variant rows (cached), and the canonical -> variant rows map."""
    extra, variants = name_variants()
    path = CACHE / "text_siglip2_n5k_atlas_variants.npy"
    T = text_table()
    if path.exists() and len(np.load(path)) == len(T) + len(extra):
        return np.load(path), variants
    full = np.concatenate([T, encode(extra)])
    np.save(path, full)
    return full, variants


class AugmentedQueries(Dataset):
    """Wraps a (Concat)PortionDataset built with the canonical table (HIDDEN = hidden_idx()):
    moves HIDDEN to `new_hidden` (the end of the table with variants); in training, swaps each
    query for a random variant of its name and fills free slots with `n_neg` absent foods
    (target 0 g, their own nutrients per gram). A negative is never similar to a present food:
    text similarity < `max_sim` and no shared word of 4+ letters."""

    def __init__(self, ds, new_hidden: int, variants: dict[int, list[int]] | None = None, n_neg: int = 0,
                 table: np.ndarray | None = None, seed: int | None = None, max_sim: float = 0.88,
                 random_count: bool = False):
        self.ds, self.t, self.feats = ds, ds.t, ds.feats
        self.old_hidden, self.new_hidden = hidden_idx(), new_hidden
        self.variants, self.n_neg, self.max_sim = variants, n_neg, max_sim
        self.seed = seed  # fixed negatives per item (evaluation) if set
        self.random_count = random_count  # 0..n_neg absent foods per item, so both cases are in-distribution
        if n_neg:
            rows = nutrient_rows()
            ok = rows.kcal.notna() & ~rows.name.isin(NOT_FOOD)
            self.pool = rows.q[ok].to_numpy()
            self.dens = np.nan_to_num(rows[["kcal", "fat_g", "carb_g", "protein_g"]].to_numpy(np.float32))
            T = text_table() if table is None else table[: len(text_table())]
            self.sim = T @ T.T
            self.words = [{w for w in str(n).lower().replace(",", " ").split() if len(w) >= 4} for n in rows.name]

    def __len__(self) -> int:
        return len(self.ds)

    def negatives(self, present: np.ndarray, rng: np.random.Generator, k: int) -> list[int]:
        out = []
        pw = set().union(*(self.words[p] for p in present)) if len(present) else set()
        for c in rng.permutation(self.pool):
            if len(out) == k:
                break
            if len(present) and self.sim[c, present].max() >= self.max_sim:
                continue
            if self.words[c] & pw:
                continue
            out.append(int(c))
        return out

    def __getitem__(self, i: int):
        tokens, depth, q, g, dens, totals, idx = self.ds[i]
        q, g, dens = q.clone(), g.clone(), dens.clone()
        named = (q >= 0) & (q != self.old_hidden)
        if self.n_neg:
            rng = np.random.default_rng(None if self.seed is None else (self.seed, int(idx)))
            k = int(rng.integers(0, self.n_neg + 1)) if self.random_count else self.n_neg
            free = torch.nonzero(q < 0).flatten()[:k]
            for slot, c in zip(free.tolist(), self.negatives(q[named].numpy(), rng, len(free))):
                q[slot], g[slot], dens[slot] = c, 0.0, torch.from_numpy(self.dens[c])
        if self.variants:
            for slot in torch.nonzero(named).flatten().tolist():
                opts = self.variants.get(int(q[slot]))
                if opts:
                    q[slot] = int(np.random.choice(opts))
        q[q == self.old_hidden] = self.new_hidden
        return tokens, depth, q, g, dens, totals, idx
