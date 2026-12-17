"""Parsing helpers for the raw Nutrition5k metadata.

Real file layout (checked against the bucket; the official README is slightly off):
- dish_metadata_cafe{1,2}.csv has NO header and NO `num_ingrs` column. Each row is
  6 dish fields followed by 7 fields per ingredient (README says 8):
    dish_id, kcal, mass, fat, carb, protein, [ingr_id, name, grams, kcal, fat, carb, protein] * n
- ingredients_metadata.csv (README says `ingredient_metadata.csv`) has a header
  `ingr,id,cal/g,fat(g),carb(g),protein(g)`; fat/carb/protein are grams per gram.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

DISH_FIELDS = ["dish_id", "total_kcal", "total_mass_g", "total_fat_g", "total_carb_g", "total_protein_g"]
INGR_FIELDS = ["ingr_id", "ingr_name", "grams", "kcal", "fat_g", "carb_g", "protein_g"]
N_DISH, N_INGR = len(DISH_FIELDS), len(INGR_FIELDS)

# (total column in dishes, column in dish_ingredients) pairs that should add up
SUM_CHECKS = {
    "mass": ("total_mass_g", "grams"),
    "kcal": ("total_kcal", "kcal"),
    "fat": ("total_fat_g", "fat_g"),
    "carb": ("total_carb_g", "carb_g"),
    "protein": ("total_protein_g", "protein_g"),
}


def parse_dish_metadata(path: Path, cafe: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse one dish metadata CSV into (dishes, dish_ingredients).

    Raises ValueError on any row whose shape doesn't fit 6 + 7*n, so a silent
    column shift can't sneak bad numbers into the tables.
    """
    dishes, ingrs = [], []
    with Path(path).open(newline="") as f:
        for line_no, row in enumerate(csv.reader(f), 1):
            extra = len(row) - N_DISH
            if extra < 0 or extra % N_INGR:
                raise ValueError(f"{path}:{line_no}: {len(row)} fields, expected 6 + 7*n")
            dish_id = row[0]
            dishes.append(
                {"dish_id": dish_id, **{k: float(v) for k, v in zip(DISH_FIELDS[1:], row[1:N_DISH])},
                 "num_ingrs": extra // N_INGR, "cafe": cafe}
            )
            for pos, start in enumerate(range(N_DISH, len(row), N_INGR)):
                chunk = row[start:start + N_INGR]
                if not chunk[0].startswith("ingr_"):
                    raise ValueError(f"{path}:{line_no}: expected ingr_ id, got {chunk[0]!r}")
                ingrs.append(
                    {"dish_id": dish_id, "position": pos, "ingr_id": chunk[0], "ingr_name": chunk[1],
                     **{k: float(v) for k, v in zip(INGR_FIELDS[2:], chunk[2:])}}
                )
    return pd.DataFrame(dishes), pd.DataFrame(ingrs)


def load_ingredient_table(path: Path) -> pd.DataFrame:
    """Per-gram nutrient densities, with ids in the same `ingr_%010d` form as the dish CSVs."""
    df = pd.read_csv(path)
    df = df.rename(columns={"ingr": "ingr_name", "cal/g": "kcal_per_g", "fat(g)": "fat_per_g",
                            "carb(g)": "carb_per_g", "protein(g)": "protein_per_g"})
    df["ingr_id"] = df["id"].map(lambda i: f"ingr_{int(i):010d}")
    return df[["ingr_id", "ingr_name", "kcal_per_g", "fat_per_g", "carb_per_g", "protein_per_g"]]


def check_sums(dishes: pd.DataFrame, ingrs: pd.DataFrame, rel_tol: float = 0.01,
               abs_tol: float = 1.0) -> pd.DataFrame:
    """Compare dish totals to the sum of their ingredients.

    A quantity is flagged when |total - sum| > max(abs_tol, rel_tol * total), so tiny
    dishes aren't flagged for rounding noise. Returns one row per (dish, quantity) flagged.
    """
    sums = ingrs.groupby("dish_id")[[c for _, c in SUM_CHECKS.values()]].sum()
    merged = dishes.set_index("dish_id").join(sums, how="left").fillna(0.0)
    out = []
    for qty, (tot_col, ing_col) in SUM_CHECKS.items():
        diff = merged[tot_col] - merged[ing_col]
        bad = diff.abs() > (rel_tol * merged[tot_col].abs()).clip(lower=abs_tol)
        out.append(pd.DataFrame({"dish_id": merged.index[bad], "quantity": qty,
                                 "total": merged.loc[bad, tot_col].values,
                                 "ingredient_sum": merged.loc[bad, ing_col].values,
                                 "diff": diff[bad].values}))
    res = pd.concat(out, ignore_index=True)
    res["rel_diff"] = res["diff"] / res["total"].where(res["total"] != 0)
    return res
