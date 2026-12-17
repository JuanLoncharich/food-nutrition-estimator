"""Export the full ingredient vocabulary -> data/ingredients_vocab.csv

Every ingredient in the official ingredient table (even if no dish uses it), with:
  n_dishes        dishes (any cafe, with metadata) that contain it
  n_dishes_train  dishes in our train split that contain it (what Model A can learn from)
plus the per-gram densities, handy when labelling your own weighed dishes.
"""

from pathlib import Path

import pandas as pd

PROC = Path("data/processed")


def main() -> None:
    table = pd.read_parquet(PROC / "ingredients.parquet")
    ingrs = pd.read_parquet(PROC / "dish_ingredients.parquet")
    train = set(Path("data/splits/train_ids.txt").read_text().split())
    n_all = ingrs.groupby("ingr_id").dish_id.nunique().rename("n_dishes")
    n_train = ingrs[ingrs.dish_id.isin(train)].groupby("ingr_id").dish_id.nunique().rename("n_dishes_train")
    vocab = (table.set_index("ingr_id").join([n_all, n_train]).fillna({"n_dishes": 0, "n_dishes_train": 0})
             .astype({"n_dishes": int, "n_dishes_train": int}).reset_index()
             .rename(columns={"ingr_id": "id", "ingr_name": "name"})
             .sort_values(["n_dishes", "name"], ascending=[False, True]))
    cols = ["id", "name", "n_dishes", "n_dishes_train", "kcal_per_g", "fat_per_g", "carb_per_g", "protein_per_g"]
    vocab[cols].to_csv("data/ingredients_vocab.csv", index=False)
    print(f"{len(vocab)} ingredients; {int((vocab.n_dishes == 0).sum())} never used in any dish; "
          f"{int((vocab.n_dishes_train == 0).sum())} absent from train")


if __name__ == "__main__":
    main()
