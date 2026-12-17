"""Train/val/test dish ids.

- test  = official `depth_test_ids.txt`, copied untouched.
- train/val = official `depth_train_ids.txt`, restricted to dishes with metadata and
  readable overhead RGB-D, minus EXCLUDE and minus every scan of a plate that also has a
  scan in test; then split 85/15 by *plate* (incremental-scan group), seed 42.
- test_cafe2 = cafe2 dishes with usable RGB-D: a second, out-of-distribution test set
  (different cafeteria, never trained on; the paper also trained on cafe1 only).

Outputs
  data/splits/{train,val,test,test_cafe2}_ids.txt
  data/splits/plates.csv   dish_id, plate_id, split (for every dish with metadata)
  reports/splits.md
"""

from pathlib import Path

import numpy as np
import pandas as pd

from food_nutrition.splits import group_incremental_scans, group_split

RAW = Path("data/raw/nutrition5k")
PROC = Path("data/processed")
OUT = Path("data/splits")
VAL_FRAC, SEED = 0.15, 42
# Dishes dropped from train/val because their label can't be trusted (decided 2026-12-17).
EXCLUDE = {
    "dish_1560974769": "2,991 g of white rice next to 1-25 g ingredients; true amount unknown",
}


def random_split_leak(pool: list[str], plates: pd.Series, n_seeds: int = 20) -> float:
    """Share of val dishes with a same-plate sibling in train under a naive per-dish split."""
    rates = []
    for s in range(n_seeds):
        val = set(np.random.default_rng(s).choice(pool, int(VAL_FRAC * len(pool)), replace=False))
        train_plates = set(plates.loc[[d for d in pool if d not in val]])
        rates.append(np.mean([plates[d] in train_plates for d in val]))
    return float(np.mean(rates))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dishes = pd.read_parquet(PROC / "dishes.parquet")
    ingrs = pd.read_parquet(PROC / "dish_ingredients.parquet")
    idx = pd.read_parquet(PROC / "overhead_index.parquet")
    ok = idx[idx.has_rgb & idx.has_depth_raw & idx.error.isna() & (idx.depth_zero_frac < 0.99)]
    usable = set(ok.dish_id) & set(dishes.dish_id)

    official = {s: (RAW / f"dish_ids/splits/depth_{s}_ids.txt").read_text().split() for s in ("train", "test")}
    plates = group_incremental_scans(ingrs)

    test = official["test"]  # untouched, even if a few dishes turn out unusable
    test_plates = set(plates.loc[test])
    usable_train = [d for d in official["train"] if d in usable]
    shares_plate = [d for d in usable_train if plates[d] in test_plates]
    pool = [d for d in usable_train if d not in EXCLUDE and d not in set(shares_plate)]
    train, val = group_split(pool, plates, VAL_FRAC, SEED)
    cafe2 = set(dishes[dishes.cafe == 2].dish_id)
    test_cafe2 = sorted(usable & cafe2)

    for name, ids in [("train", train), ("val", val), ("test", test), ("test_cafe2", test_cafe2)]:
        (OUT / f"{name}_ids.txt").write_text("\n".join(ids) + "\n")
    split_of = {**{d: "train" for d in train}, **{d: "val" for d in val}, **{d: "test" for d in test},
                **{d: "test_cafe2" for d in test_cafe2}}
    table = plates.reset_index().assign(split=lambda t: t.dish_id.map(split_of).fillna("unused"))
    table.to_csv(OUT / "plates.csv", index=False)

    # --- diagnostics --------------------------------------------------------
    sizes = plates.value_counts()
    in_train = set(plates.loc[[d for d in official["train"] if d in plates.index]])
    in_test = set(plates.loc[[d for d in official["test"] if d in plates.index]])
    cross = sorted(in_train & in_test)
    leak = random_split_leak(pool, plates)
    pool_plates = plates.loc[pool].nunique()
    lines = [
        "# Splits", "",
        "## Incremental-scan groups (plates)", "",
        f"- {len(plates)} dishes -> {plates.nunique()} plates; plate size: "
        f"median {sizes.median():.0f}, mean {sizes.mean():.2f}, max {sizes.max()}",
        f"- plates of size 1: {(sizes == 1).sum()}, size 2-5: {sizes.between(2, 5).sum()}, "
        f"size > 5: {(sizes > 5).sum()}",
        f"- plates that span both official depth_train and depth_test: {len(cross)} {cross[:10]}",
        "  (either heuristic false positives or small leaks in the official split; test is kept untouched)",
        "", "## Why group?", "",
        f"With a naive per-dish random 15% val split of the train pool, **{leak:.0%} of val dishes** "
        "would have a scan of the same physical plate in train (mean over 20 seeds). "
        "The grouped split has 0% by construction.",
        "", "## Result", "",
        f"- official depth_train: {len(official['train'])} ids; usable (metadata + readable RGB-D): "
        f"{len(usable_train)}",
        f"- removed: {len(shares_plate)} scans of plates that also appear in test; "
        f"{len(EXCLUDE)} untrustworthy label(s): {EXCLUDE}",
        f"- train: {len(train)} dishes, val: {len(val)} dishes ({len(val) / len(pool):.1%}), "
        f"from {pool_plates} plates, seed {SEED}",
        f"- test: {len(test)} dishes (official, untouched); "
        f"{sum(d not in usable for d in test)} of them lack usable RGB-D",
        f"- test_cafe2: {len(test_cafe2)} dishes (cafe2 with usable RGB-D; out-of-distribution test, "
        "totals recomputed from ingredients)",
        "", "## Sanity: are train and val alike?", "",
        dishes.set_index("dish_id").loc[train + val]
        .assign(split=lambda t: t.index.map(split_of))
        .groupby("split")[["total_kcal", "total_mass_g", "num_ingrs"]].describe()
        .T.loc[(slice(None), ["mean", "50%", "std"]), :].round(1).to_markdown(),
    ]
    Path("reports/splits.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
