# food-nutrition-estimator

Estimate the weight, calories and macros of a meal from a single overhead photo.
Final project for an AI course.

- **Model A** ("what is there"): pretrained backbone (ConvNeXt-Tiny / DINOv2 ViT-S)
  fine-tuned for multi-label ingredient recognition.
- **Model B** ("how much"): attention model, one query per detected ingredient over
  Model A features + a Depth Anything V2 depth map → grams per ingredient.
- **Nutrition** = grams × per-gram density from the ingredient table (no learning).

Data: [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k)
(CC BY 4.0), overhead RealSense RGB-D only.

## Layout

```
src/food_nutrition/   library code (parsing, splits; models later)
scripts/              runnable steps, one per stage
tests/                unit tests for the parts that must not silently break
data/                 git-ignored: raw downloads + processed Parquet
  ingredients_vocab.csv   (versioned) full ingredient vocabulary
  splits/                 (versioned) train/val/test dish ids
reports/              EDA and data-quality reports (+ figures/)
```

## Reproduce Phase 1 (data)

```bash
uv sync                                   # Python 3.12, PyTorch cu130 (Blackwell OK)
uv run scripts/check_gpu.py               # tiny GPU sanity test
uv run scripts/download_nutrition5k.py    # ~2.5 GB, resumable; re-run to resume
uv run scripts/build_tables.py            # -> data/processed/*.parquet, reports/metadata_validation.md
uv run scripts/check_integrity.py         # -> reports/integrity.md
uv run scripts/make_splits.py             # -> data/splits/, reports/splits.md
uv run scripts/eda.py                     # -> reports/eda.md + figures
uv run scripts/make_vocab.py              # -> data/ingredients_vocab.csv
uv run pytest
```

## Notes on the raw data (differs from the official README)

- The ingredient file is `metadata/ingredients_metadata.csv` (README: `ingredient_metadata.csv`).
- Dish rows have no `num_ingrs` column, and each ingredient takes 7 fields (README: 8).
- Use the `depth_*` split files for RGB-D; `rgb_*` splits are for the side-angle videos.
- Many dish ids are *incremental scans* of the same physical plate, so validation is
  split by plate, not by dish (see `reports/splits.md`).
