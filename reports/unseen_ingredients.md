# Step 1 (plan v2): weighing ingredients never seen in training, asked for by name (val)

Model B with SigLIP 2 name embeddings as queries, on *pretrained* (not fine-tuned) ConvNeXt-T DINOv3
tokens, no depth, best Optuna config. 3 folds of 25 held-out ingredients (from those
visible in >= 10 train dishes), seeds [0, 1]. Mean over folds and seeds.

## Held-out ingredients: grams error per ingredient (sum |error| / sum truth)

| Model | grams %MAE | kcal %MAE |
|---|---|---|
| control (trained WITH them) | 27.6% (± 4.6% entre folds) | 24.5% (± 2.8% entre folds) |
| **held out, asked by name** | **51.1% (± 10.4% entre folds)** | **48.1% (± 13.5% entre folds)** |
| held out, asked as generic "food" | 104.1% (± 43.3% entre folds) | 94.3% (± 30.2% entre folds) |
| constant (median visible ingredient) | 86.2% (± 20.2% entre folds) | 83.0% (± 17.0% entre folds) |

Same metric on the ingredients that were *not* held out: control 24.9%, fold models 25.0%.

## Dishes that contain a held-out ingredient: dish totals

| Model | mass %MAE | kcal %MAE |
|---|---|---|
| control | 12.8% (± 0.0% entre folds) | 13.2% (± 0.4% entre folds) |
| held out, by name | 17.9% (± 3.6% entre folds) | 17.5% (± 4.0% entre folds) |
| held out, generic | 21.4% (± 3.7% entre folds) | 21.5% (± 3.6% entre folds) |

## Per held-out ingredient (seed 0, grams %MAE), most frequent in val first

|   fold | ingredient       |   val_queries |   true_mean_g |   control |   name |   generic |
|-------:|:-----------------|--------------:|--------------:|----------:|-------:|----------:|
|      1 | arugula          |            64 |        16.527 |     0.507 |  0.668 |     2.359 |
|      2 | broccoli         |            62 |        64.227 |     0.234 |  0.531 |     0.542 |
|      1 | onions           |            50 |         7.212 |     0.398 |  0.373 |     6.851 |
|      2 | mixed greens     |            50 |        35.425 |     0.415 |  0.541 |     1.231 |
|      1 | cherry tomatoes  |            46 |        18.65  |     0.367 |  0.421 |     2.073 |
|      0 | cheese pizza     |            45 |        62.778 |     0.199 |  0.313 |     0.31  |
|      0 | spinach (raw)    |            43 |        19.164 |     0.569 |  0.73  |     1.852 |
|      2 | white rice       |            40 |        32.105 |     0.22  |  0.691 |     1.278 |
|      2 | vinegar          |            36 |         4.777 |     0.284 |  0.497 |    10.588 |
|      1 | wheat berry      |            34 |        17.869 |     0.411 |  0.582 |     1.846 |
|      2 | caesar salad     |            32 |        79.594 |     0.297 |  0.397 |     0.461 |
|      2 | fish             |            31 |        92.656 |     0.175 |  0.277 |     0.485 |
|      0 | sweet potato     |            29 |        68.891 |     0.283 |  0.276 |     0.25  |
|      2 | scrambled eggs   |            29 |       158.138 |     0.164 |  0.579 |     0.6   |
|      2 | brown rice       |            27 |        24.469 |     0.273 |  0.443 |     1.355 |
|      2 | roasted potatoes |            27 |        71.444 |     0.314 |  0.425 |     0.399 |
|      0 | beef             |            24 |        58.938 |     0.232 |  0.305 |     0.328 |
|      0 | garlic           |            23 |         5.251 |     0.359 |  0.353 |     9.47  |
|      1 | quinoa           |            21 |        75.548 |     0.33  |  0.783 |     0.906 |
|      1 | olives           |            20 |        44.519 |     0.331 |  0.498 |     0.671 |
|      2 | mushroom         |            20 |        36.432 |     0.333 |  0.897 |     1.101 |
|      2 | salmon           |            20 |       148.619 |     0.156 |  0.419 |     0.579 |
|      1 | millet           |            19 |        10.582 |     0.33  |  1.074 |     3.736 |
|      0 | cauliflower      |            19 |        68.688 |     0.279 |  0.667 |     0.59  |
|      0 | shallots         |            19 |         4.741 |     0.364 |  0.267 |     9.068 |
|      2 | bacon            |            18 |        21.778 |     0.261 |  0.908 |     1.791 |
|      0 | grapes           |            17 |        71.765 |     0.24  |  0.297 |     0.306 |
|      0 | kale             |            17 |        21.103 |     0.513 |  0.717 |     1.622 |
|      2 | strawberries     |            16 |        68.545 |     0.154 |  0.482 |     0.252 |
|      1 | figs             |            15 |         7.349 |     0.26  |  0.449 |     5.207 |

## Folds

- fold 0: artichokes, asparagus, beef, bell peppers, bulgur, cantaloupe, cauliflower, cheese pizza, cranberries, feta cheese, garlic, granola, grapes, green beans, hash browns, kale, ketchup, lemon juice, mayonnaise, shallots, spinach (raw), sweet potato, tofu, tuna, walnuts
- fold 1: arugula, cherry tomatoes, chicken breast, chicken thighs, cream, eggplant, figs, fried rice, grilled chicken, jicama, lime, mangos, millet, olives, onions, orange, parsley, pepperoni pizza, pineapple, pumpkin seeds, quinoa, salsa, snow peas, sugar, wheat berry
- fold 2: avocado, bacon, berries, blackberries, broccoli, brown rice, caesar salad, chicken apple sausage, corn, cream cheese, eggs, fish, mixed greens, mushroom, pears, pepper, raspberries, roasted potatoes, salmon, scrambled eggs, sour cream, strawberries, vinegar, white rice, yam

