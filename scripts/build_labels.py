"""Model A/B targets from the ingredient rows (rules in src/food_nutrition/labels.py).

Outputs
  data/classes.csv                    (versioned) class_idx, ingr_id, name, dishes per split
  data/processed/labels.parquet       every ingredient row of every split dish + visible/class
  data/processed/dish_targets.parquet per dish: classes present, hidden and `other` grams/kcal
  reports/labels.md
"""

from pathlib import Path

import pandas as pd

from food_nutrition import labels as L

PROC = Path("data/processed")
SPLITS = ["train", "val", "test", "test_cafe2"]


def main() -> None:
    dishes = pd.read_parquet(PROC / "dishes.parquet").set_index("dish_id")
    ingrs = pd.read_parquet(PROC / "dish_ingredients.parquet")
    split = {d: s for s in SPLITS for d in Path(f"data/splits/{s}_ids.txt").read_text().split()}
    rows = ingrs[ingrs.dish_id.isin(split)].assign(split=lambda t: t.dish_id.map(split))

    vis = L.visible_mask(rows, dishes.total_mass_g)
    classes = L.build_classes(rows[vis & (rows.split == "train")])
    rows = L.assign_classes(rows, dishes.total_mass_g, classes)

    # per-class dish counts in every split (visible rows only)
    v = rows[rows.visible]
    per_split = v.groupby(["class_idx", "split"]).dish_id.nunique().unstack(fill_value=0)
    classes = classes.join(per_split.reindex(columns=SPLITS, fill_value=0).add_prefix("n_"), on="class_idx")
    classes = classes.drop(columns="n_train_dishes").rename(columns={"ingr_name": "name"})
    classes.to_csv("data/classes.csv", index=False)
    rows.to_parquet(PROC / "labels.parquet", index=False)

    is_other = rows.class_name == L.OTHER
    agg = rows.assign(
        hidden_g=rows.grams.where(~rows.visible, 0), hidden_kcal=rows.kcal.where(~rows.visible, 0),
        other_g=rows.grams.where(is_other, 0), other_kcal=rows.kcal.where(is_other, 0),
    ).groupby("dish_id").agg(split=("split", "first"), n_classes=("class_idx", "nunique"),
                             hidden_g=("hidden_g", "sum"), hidden_kcal=("hidden_kcal", "sum"),
                             other_g=("other_g", "sum"), other_kcal=("other_kcal", "sum"))
    agg = agg.join(dishes[["total_mass_g", "total_kcal"]])
    agg["empty_plate"] = agg.n_classes == 0
    agg.reset_index().to_parquet(PROC / "dish_targets.parquet", index=False)

    summary = agg.groupby("split").agg(
        dishes=("n_classes", "size"), classes_per_dish=("n_classes", "mean"),
        empty_plates=("empty_plate", "sum"),
        hidden_kcal_share=("hidden_kcal", "sum"), other_kcal_share=("other_kcal", "sum"),
        total_kcal=("total_kcal", "sum"),
    ).reindex(SPLITS)
    for c in ("hidden_kcal_share", "other_kcal_share"):
        summary[c] = (summary[c] / summary.total_kcal).map("{:.1%}".format)
    summary = summary.drop(columns="total_kcal").round(2)

    other_members = (v[v.class_name == L.OTHER].groupby(["ingr_name", "split"]).dish_id.nunique()
                     .unstack(fill_value=0).reindex(columns=SPLITS, fill_value=0)
                     .sort_values("train", ascending=False))
    weakest = classes[classes.ingr_id != L.OTHER].nsmallest(10, "n_train")[["name", "n_train", "n_val", "n_test"]]
    lines = [
        "# Model A labels", "",
        "## Rules", "",
        f"- **visible** if grams >= {L.MIN_GRAMS:g} or grams >= {L.MIN_FRAC:.0%} of the dish mass; "
        "invisible rows are not targets.",
        f"- **own class** if visible in >= {L.MIN_TRAIN_DISHES} *train* dishes; otherwise `{L.OTHER}`.",
        f"- `{'`, `'.join(sorted(L.UNKNOWN_FOOD))}` (unknown food) -> `{L.OTHER}`; "
        f"`{'`, `'.join(sorted(L.EMPTY_PLATE))}` -> no positive label (empty plate).",
        "- Rows keep their original `ingr_id`, so grams and the true nutrient density stay known "
        f"even for `{L.OTHER}`.",
        "", f"Result: **{len(classes) - 1} classes + `{L.OTHER}`** (list in `data/classes.csv`).", "",
        "## Per split", "",
        "`hidden_kcal_share` = kcal in invisible rows (out of reach for the image models); "
        f"`other_kcal_share` = kcal in visible rows labelled `{L.OTHER}` (the app asks the user).", "",
        summary.to_markdown(), "",
        "## Least frequent own classes", "", weakest.to_markdown(index=False), "",
        f"## What `{L.OTHER}` contains (visible dishes per split)", "",
        f"{len(other_members)} ingredients; the 25 most frequent in train:", "",
        other_members.head(25).to_markdown(), "",
    ]
    Path("reports/labels.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:24]))


if __name__ == "__main__":
    main()
