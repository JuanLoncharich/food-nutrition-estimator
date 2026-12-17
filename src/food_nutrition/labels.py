"""Model A labels: which ingredients count as "present", and which get their own class.

Decisions (2026-12-17, see reports/labels.md for the numbers behind them):
- Nutrition5k lists recipe ingredients, including invisible ones (0.3 g of salt). An
  ingredient is *visible* if grams >= MIN_GRAMS or grams >= MIN_FRAC of the dish mass;
  invisible rows are not targets (in train they hold ~2% of kcal).
- A visible ingredient gets its own class if it is visible in >= MIN_TRAIN_DISHES train
  dishes; rarer ones, and the unknown `deprecated` food, map to OTHER (the app will ask
  the user what it is).
- `plate only` (an empty plate) is kept as a dish with no positive labels: with one
  sigmoid per class, "everything off" already means "no food".
"""

from __future__ import annotations

import pandas as pd

MIN_GRAMS = 3.0
MIN_FRAC = 0.02
MIN_TRAIN_DISHES = 20
OTHER = "other"
UNKNOWN_FOOD = {"deprecated"}
EMPTY_PLATE = {"plate only"}


def visible_mask(ingrs: pd.DataFrame, dish_mass: pd.Series) -> pd.Series:
    """ingrs: rows with dish_id, ingr_name, grams. dish_mass: dish_id -> total grams."""
    frac = ingrs.grams / ingrs.dish_id.map(dish_mass)
    real_food = ~ingrs.ingr_name.isin(EMPTY_PLATE)
    return real_food & ((ingrs.grams >= MIN_GRAMS) | (frac >= MIN_FRAC))


def build_classes(train_rows: pd.DataFrame) -> pd.DataFrame:
    """Class list from *visible train rows only*: one class per frequent ingredient, then OTHER.

    Sorted by frequency so class 0 is the most common one. OTHER is always the last index.
    """
    known = train_rows[~train_rows.ingr_name.isin(UNKNOWN_FOOD)]
    counts = known.groupby(["ingr_id", "ingr_name"]).dish_id.nunique().rename("n_train_dishes").reset_index()
    kept = counts[counts.n_train_dishes >= MIN_TRAIN_DISHES]
    kept = kept.sort_values(["n_train_dishes", "ingr_name"], ascending=[False, True])
    other_n = train_rows[~train_rows.ingr_id.isin(kept.ingr_id)].dish_id.nunique()
    classes = pd.concat([kept, pd.DataFrame([{"ingr_id": OTHER, "ingr_name": OTHER, "n_train_dishes": other_n}])])
    return classes.reset_index(drop=True).rename_axis("class_idx").reset_index()


def assign_classes(ingrs: pd.DataFrame, dish_mass: pd.Series, classes: pd.DataFrame) -> pd.DataFrame:
    """Add `visible` and `class_name` / `class_idx` (NA for invisible rows) to ingredient rows."""
    out = ingrs.copy()
    out["visible"] = visible_mask(out, dish_mass)
    own = classes[classes.ingr_id != OTHER].set_index("ingr_id")
    other_idx = int(classes.loc[classes.ingr_id == OTHER, "class_idx"].iloc[0])
    out["class_name"] = out.ingr_id.map(own.ingr_name).fillna(OTHER).where(out.visible)
    out["class_idx"] = out.ingr_id.map(own.class_idx).fillna(other_idx).where(out.visible).astype("Int64")
    return out
