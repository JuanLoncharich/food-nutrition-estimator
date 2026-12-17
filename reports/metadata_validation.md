# Metadata validation

## Shape

- dishes parsed: 5006 (cafe1 4768, cafe2 238); by period: {'cafe1': 3471, 'cafe1_early': 1297, 'cafe2': 238}
- `cafe1_early` = ids before 1556572657, outside the cafe1 range given in dish_ids/README
- dish-ingredient rows: 28455
- distinct ingredients used: 256 of 555 in the ingredient table

## Duplicates

- duplicated dish_id rows: 0 (0 ids)
- same ingredient listed twice in one dish: 0 rows in 0 dishes (kept as-is; they add up in the sums)

## Ingredient ids vs ingredient table

- rows with an ingr_id missing from the table: 0
- rows where the name differs from the table: 109 (e.g. [['bean(seed)', 'bean(seed) '], ['', 'balsamic vinegar'], ['', 'pizza dough'], ['', 'pizza sauce'], ['', 'oil']])
  -> fixed: dish_ingredients.ingr_name now always comes from the ingredient table (raw empty names / stray spaces dropped).

## Dish totals vs sum of ingredients

Flagged when |total - sum| > max(1, 1% of total) (grams or kcal).

- dishes with at least one mismatch: 477 of 5006

Mismatching dishes by period and quantity:

| period      |   carb |   fat |   kcal |   mass |   protein |
|:------------|-------:|------:|-------:|-------:|----------:|
| cafe1       |      0 |     0 |      0 |      6 |         0 |
| cafe1_early |      0 |     0 |      0 |    233 |         0 |
| cafe2       |    222 |   216 |    238 |      0 |       232 |

- cafe2: all dish-level kcal/fat/carb/protein totals are 0 in the raw CSV, while the per-ingredient values are filled. If cafe2 is ever used, recompute its totals from the ingredients.

Size of the mismatches:

| quantity   |   dishes |   median_abs_diff |   max_abs_diff |
|:-----------|---------:|------------------:|---------------:|
| carb       |      222 |           13.6174 |        96.3388 |
| fat        |      216 |           12.5367 |        60.63   |
| kcal       |      238 |          218.357  |       814.763  |
| mass       |      239 |            3      |      7935      |
| protein    |      232 |           12.7448 |        55.6071 |

- dishes with total mass or kcal <= 0: 240 (by period: {'cafe2': 238, 'cafe1': 2}); non-cafe2 ones: [['dish_1557861216', 1.0, 1], ['dish_1556575700', 86.0, 1]]

## Per-ingredient kcal vs grams x table density

Our pipeline will compute kcal = grams x kcal/g, so the labels should agree with the table.
- rows off by > max(1 kcal, 5%): 0 of 28455 (0 ingredients)
- median |relative error| over all rows: 0.0000

## Fixes applied to the saved tables

- cafe2 (238 dishes): kcal/fat/carb/protein totals recomputed from ingredient rows (column `totals_recomputed`).
