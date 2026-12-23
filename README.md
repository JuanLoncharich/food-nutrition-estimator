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

**Project log (decisions, results, lessons): [`docs/BITACORA.md`](docs/BITACORA.md).**

**Photo app (local UI):** `uv run scripts/app.py` → http://127.0.0.1:7860 (add `--lan` to use it from
the phone on the same network); see bitácora §3.17–3.18. Fonts: Young Serif and Onest (SIL OFL 1.1).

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
uv run scripts/build_labels.py            # -> data/classes.csv, labels, reports/labels.md
uv run pytest
```

## Data decisions

- **Splits** (`reports/splits.md`): official test untouched; train/val split 85/15 *by plate*
  (seed 42); scans of plates that also appear in test are removed from train; one label error
  (2,991 g of rice) excluded; cafe2 kept apart as an out-of-distribution test set (`test_cafe2`).
- **Labels** (`reports/labels.md`): an ingredient is present if ≥ 3 g or ≥ 2% of the dish;
  95 classes with ≥ 20 train dishes + `other` (rare ingredients and the unknown `deprecated`
  food; the app will ask the user). An empty plate has no positive labels.

## Notes on the raw data (differs from the official README)

- The ingredient file is `metadata/ingredients_metadata.csv` (README: `ingredient_metadata.csv`).
- Dish rows have no `num_ingrs` column, and each ingredient takes 7 fields (README: 8).
- Use the `depth_*` split files for RGB-D; `rgb_*` splits are for the side-angle videos.
- Many dish ids are *incremental scans* of the same physical plate, so validation is
  split by plate, not by dish (see `reports/splits.md`).

## Data sources and attribution

- **Nutrition5k** (Thames et al., CVPR 2021), Google Research. CC BY 4.0.
- **Smart24Food Atlas**: Contreras-Guillén IA, Leeson S, Gili RV, Carlino B, Irrazabal E, Oliveira da Silva
  Pacheco S, Pacheco FJ. *SMART24Food Atlas*. Universidad Adventista del Plata, Argentina.
  https://smart24food.uap.edu.ar/atlas/ · paper: PLoS One 21(9): e0359331 (2026),
  https://doi.org/10.1371/journal.pone.0359331. Original material under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); photos of branded products are not relicensed
  and are excluded here. We use the photos, portion weights and nutrient composition (raw files are not
  redistributed in this repository; see `scripts/explore_smart24food.py`).

