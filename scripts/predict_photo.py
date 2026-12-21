"""Estimate grams, kcal and macros of a meal photo with the combined model (plan v2).

    uv run scripts/predict_photo.py foto.jpg                                  # suggestions only
    uv run scripts/predict_photo.py foto.jpg --foods "milanesa de carne; puré de papa"
    uv run scripts/predict_photo.py foto.jpg --foods "..." --json

Without --foods it prints zero-shot suggestions (SigLIP 2, untrained for this) and, as a provisional
estimate, weighs the top --auto suggestions. With --foods it weighs exactly those names (any wording,
Spanish or English). Best results: one plate, landscape (horizontal) photo -- the model center-crops to
4:3 landscape --, shot from about 45 degrees or from above, with the plate and cutlery in frame (that is
what the training photos look like).
"""

import argparse
from pathlib import Path

from food_nutrition.infer import Estimator, open_photo, report, to_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("photo", type=Path)
    ap.add_argument("--foods", help="food names separated by ';'")
    ap.add_argument("--auto", type=int, default=2, help="without --foods: weigh the top N suggestions")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    photo = open_photo(args.photo)
    est = Estimator()
    if args.foods:
        foods = [f.strip() for f in args.foods.split(";") if f.strip()]
    else:
        sug = est.suggest(photo)
        print("Suggested foods (zero-shot, unreliable; confirm with --foods):\n")
        print(sug.round(3).to_markdown(index=False), "\n")
        foods = sug.name.head(args.auto).tolist()
        print(f"Provisional estimate with the top {args.auto}: {foods}\n")
    items, hidden = est.grams(photo, foods)
    print(to_json(items, hidden, est.hidden_per_g) if args.json else report(items, hidden, est.hidden_per_g))


if __name__ == "__main__":
    main()
