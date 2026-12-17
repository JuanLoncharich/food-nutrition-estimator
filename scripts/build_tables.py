"""Raw Nutrition5k CSVs -> clean Parquet tables + a validation report.

Outputs
  data/processed/dishes.parquet            one row per dish (totals, num_ingrs, cafe)
  data/processed/dish_ingredients.parquet  one row per (dish, ingredient)
  data/processed/ingredients.parquet       per-gram nutrient densities (USDA-based)
  reports/metadata_validation.md           what was checked and what failed
  reports/tables/sum_mismatches.csv        dishes whose ingredient sums != totals
  reports/tables/density_mismatches.csv    ingredient rows whose kcal != grams * kcal/g
"""

from pathlib import Path

import pandas as pd

from food_nutrition.nutrition5k import check_sums, load_ingredient_table, parse_dish_metadata

RAW = Path("data/raw/nutrition5k")
OUT = Path("data/processed")
REPORTS = Path("reports")
DENSITY_REL_TOL = 0.05  # per-ingredient kcal vs grams*density
# dish_ids/README: "Cafe 1 data consists of all dish ids from dish_1556572657 ...".
# cafe1's CSV also holds ~1.3k earlier ids (no overhead imagery, not in any split).
CAFE1_START = 1556572657


def period(row) -> str:
    if row.cafe == 2:
        return "cafe2"
    return "cafe1" if int(row.dish_id[5:]) >= CAFE1_START else "cafe1_early"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (REPORTS / "tables").mkdir(parents=True, exist_ok=True)

    parts = [parse_dish_metadata(RAW / f"metadata/dish_metadata_cafe{c}.csv", cafe=c) for c in (1, 2)]
    dishes = pd.concat([d for d, _ in parts], ignore_index=True)
    ingrs = pd.concat([i for _, i in parts], ignore_index=True)
    table = load_ingredient_table(RAW / "metadata/ingredients_metadata.csv")
    dishes["period"] = dishes.apply(period, axis=1)
    lines = ["# Metadata validation", ""]

    # --- duplicates ---------------------------------------------------------
    dup_dishes = dishes[dishes.duplicated("dish_id", keep=False)].sort_values("dish_id")
    identical = dup_dishes.drop(columns="cafe").duplicated(keep=False).all() if len(dup_dishes) else True
    dup_ingr_rows = ingrs[ingrs.duplicated(["dish_id", "ingr_id"], keep=False)]
    lines += [
        "## Shape", "",
        f"- dishes parsed: {len(dishes)} (cafe1 {sum(dishes.cafe == 1)}, cafe2 {sum(dishes.cafe == 2)}); "
        f"by period: {dishes.period.value_counts().to_dict()}",
        f"- `cafe1_early` = ids before {CAFE1_START}, outside the cafe1 range given in dish_ids/README",
        f"- dish-ingredient rows: {len(ingrs)}",
        f"- distinct ingredients used: {ingrs.ingr_id.nunique()} of {len(table)} in the ingredient table",
        "", "## Duplicates", "",
        f"- duplicated dish_id rows: {len(dup_dishes)} ({dup_dishes.dish_id.nunique()} ids)"
        + (", all identical copies" if len(dup_dishes) and identical else ""),
        f"- same ingredient listed twice in one dish: {len(dup_ingr_rows)} rows in "
        f"{dup_ingr_rows.dish_id.nunique()} dishes (kept as-is; they add up in the sums)",
    ]
    # Exact duplicate rows carry no information; drop them so ids are unique.
    if len(dup_dishes):
        dishes = dishes.drop_duplicates("dish_id", keep="first")
        ingrs = ingrs.drop_duplicates(["dish_id", "position"], keep="first")

    # --- ingredient ids/names agree with the ingredient table ---------------
    known = ingrs.merge(table, on="ingr_id", how="left", suffixes=("", "_table"))
    unknown = known[known.kcal_per_g.isna()]
    name_mismatch = known[known.kcal_per_g.notna() & (known.ingr_name != known.ingr_name_table)]
    lines += [
        "", "## Ingredient ids vs ingredient table", "",
        f"- rows with an ingr_id missing from the table: {len(unknown)}",
        f"- rows where the name differs from the table: {len(name_mismatch)}"
        + (f" (e.g. {name_mismatch[['ingr_name', 'ingr_name_table']].drop_duplicates().head(5).values.tolist()})"
           if len(name_mismatch) else ""),
        "  -> fixed: dish_ingredients.ingr_name now always comes from the ingredient table "
        "(raw empty names / stray spaces dropped).",
    ]
    ingrs["ingr_name"] = ingrs.ingr_id.map(table.set_index("ingr_id").ingr_name.str.strip())
    table["ingr_name"] = table.ingr_name.str.strip()

    # --- dish totals == sum of ingredients ----------------------------------
    sums = check_sums(dishes, ingrs)
    sums.to_csv(REPORTS / "tables/sum_mismatches.csv", index=False)
    zero = dishes[(dishes.total_mass_g <= 0) | (dishes.total_kcal <= 0)]
    lines += [
        "", "## Dish totals vs sum of ingredients", "",
        "Flagged when |total - sum| > max(1, 1% of total) (grams or kcal).", "",
        f"- dishes with at least one mismatch: {sums.dish_id.nunique()} of {len(dishes)}",
        "", "Mismatching dishes by period and quantity:", "",
        sums.merge(dishes[["dish_id", "period"]]).pivot_table(index="period", columns="quantity",
                                                              values="dish_id", aggfunc="nunique", fill_value=0)
        .to_markdown() if len(sums) else "",
        "", "- cafe2: all dish-level kcal/fat/carb/protein totals are 0 in the raw CSV, while the per-ingredient "
        "values are filled. If cafe2 is ever used, recompute its totals from the ingredients.",
        "", "Size of the mismatches:", "",
        sums.groupby("quantity").agg(dishes=("dish_id", "nunique"),
                                         median_abs_diff=("diff", lambda d: d.abs().median()),
                                         max_abs_diff=("diff", lambda d: d.abs().max()))
        .to_markdown() if len(sums) else "- none",
        "", f"- dishes with total mass or kcal <= 0: {len(zero)} (by period: {zero.period.value_counts().to_dict()}); "
        f"non-cafe2 ones: {zero[zero.cafe != 2][['dish_id', 'total_mass_g', 'num_ingrs']].values.tolist()}",
    ]

    # --- per-ingredient kcal == grams * density (what our pipeline will do) --
    k = known[known.kcal_per_g.notna()].copy()
    k["kcal_expected"] = k.grams * k.kcal_per_g
    k["rel_err"] = (k.kcal - k.kcal_expected) / k.kcal_expected.where(k.kcal_expected > 0)
    bad = k[(k.kcal - k.kcal_expected).abs() > (DENSITY_REL_TOL * k.kcal_expected).clip(lower=1.0)]
    bad[["dish_id", "ingr_id", "ingr_name", "grams", "kcal", "kcal_expected", "rel_err"]].to_csv(
        REPORTS / "tables/density_mismatches.csv", index=False)
    lines += [
        "", "## Per-ingredient kcal vs grams x table density", "",
        "Our pipeline will compute kcal = grams x kcal/g, so the labels should agree with the table.",
        f"- rows off by > max(1 kcal, {DENSITY_REL_TOL:.0%}): {len(bad)} of {len(k)} "
        f"({bad.ingr_id.nunique()} ingredients)",
        f"- median |relative error| over all rows: {k.rel_err.abs().median():.4f}",
    ]
    if len(bad):
        top = bad.groupby("ingr_name").size().sort_values(ascending=False).head(10)
        lines += ["- most affected ingredients: " + ", ".join(f"{n} ({c})" for n, c in top.items())]

    # cafe2's dish-level kcal/macros are all 0 in the raw CSV; its per-ingredient values are fine
    # (and cafe2 mass totals do match the ingredient sums), so rebuild the totals from them.
    sums_by_dish = ingrs.groupby("dish_id")[["kcal", "fat_g", "carb_g", "protein_g"]].sum()
    c2 = dishes.cafe == 2
    for tot, col in [("total_kcal", "kcal"), ("total_fat_g", "fat_g"), ("total_carb_g", "carb_g"),
                     ("total_protein_g", "protein_g")]:
        dishes.loc[c2, tot] = dishes.loc[c2, "dish_id"].map(sums_by_dish[col]).values
    dishes["totals_recomputed"] = c2
    lines += ["", "## Fixes applied to the saved tables", "",
              f"- cafe2 ({c2.sum()} dishes): kcal/fat/carb/protein totals recomputed from ingredient rows "
              "(column `totals_recomputed`)."]

    dishes.to_parquet(OUT / "dishes.parquet", index=False)
    ingrs.to_parquet(OUT / "dish_ingredients.parquet", index=False)
    table.to_parquet(OUT / "ingredients.parquet", index=False)
    (REPORTS / "metadata_validation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
