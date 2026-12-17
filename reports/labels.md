# Model A labels

## Rules

- **visible** if grams >= 3 or grams >= 2% of the dish mass; invisible rows are not targets.
- **own class** if visible in >= 20 *train* dishes; otherwise `other`.
- `deprecated` (unknown food) -> `other`; `plate only` -> no positive label (empty plate).
- Rows keep their original `ingr_id`, so grams and the true nutrient density stay known even for `other`.

Result: **95 classes + `other`** (list in `data/classes.csv`).

## Per split

`hidden_kcal_share` = kcal in invisible rows (out of reach for the image models); `other_kcal_share` = kcal in visible rows labelled `other` (the app asks the user).

| split      |   dishes |   classes_per_dish |   empty_plates | hidden_kcal_share   | other_kcal_share   |
|:-----------|---------:|-------------------:|---------------:|:--------------------|:-------------------|
| train      |     2326 |               4.43 |              1 | 1.6%                | 8.6%               |
| val        |      412 |               4.52 |              0 | 1.7%                | 11.0%              |
| test       |      507 |               4.14 |              1 | 1.6%                | 12.4%              |
| test_cafe2 |      228 |               2.6  |              0 | 1.5%                | 33.8%              |

## Least frequent own classes

| name        |   n_train |   n_val |   n_test |
|:------------|----------:|--------:|---------:|
| bulgur      |        20 |      10 |        5 |
| couscous    |        20 |       4 |        1 |
| white beans |        21 |       2 |        0 |
| cranberries |        22 |       3 |        0 |
| figs        |        22 |      15 |        1 |
| hash browns |        22 |       2 |        4 |
| snow peas   |        22 |       2 |        2 |
| tomatillo   |        22 |      11 |        0 |
| chickpeas   |        23 |       2 |       15 |
| cheese      |        24 |       6 |        1 |

## What `other` contains (visible dishes per split)

139 ingredients; the 25 most frequent in train:

| ingr_name        |   train |   val |   test |   test_cafe2 |
|:-----------------|--------:|------:|-------:|-------------:|
| feta cheese      |      19 |     1 |      4 |            0 |
| grilled chicken  |      18 |     2 |      6 |            0 |
| eggs             |      18 |     6 |      6 |            4 |
| mandarin oranges |      18 |     4 |      4 |            0 |
| turkey bacon     |      18 |     1 |      5 |            0 |
| tatsoi           |      18 |     2 |      3 |            0 |
| sour cream       |      18 |    10 |      2 |            2 |
| jalapenos        |      18 |     3 |      6 |            5 |
| bagels           |      17 |     2 |      6 |            0 |
| fried rice       |      17 |     6 |      4 |            4 |
| cream            |      17 |     5 |      8 |            5 |
| walnuts          |      17 |     5 |      4 |            0 |
| turnips          |      17 |     1 |      0 |            0 |
| rice noodles     |      16 |     2 |      0 |            0 |
| tortilla         |      16 |     6 |      0 |            2 |
| deprecated       |      16 |     7 |      8 |            0 |
| tuna             |      16 |     0 |      0 |            0 |
| jicama           |      15 |     6 |      0 |            1 |
| cream cheese     |      15 |     2 |      5 |            1 |
| pasta            |      15 |     9 |      2 |            2 |
| chayote squash   |      15 |     1 |      2 |            0 |
| mangos           |      14 |     3 |      0 |            1 |
| mayonnaise       |      13 |     3 |      8 |            3 |
| lentils          |      13 |     1 |      8 |            1 |
| pumpkin seeds    |      13 |     2 |      2 |            1 |

