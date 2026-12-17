# Model B: final runs (val)

Best Optuna trial #54 (objective 0.1592 = mean of mass and kcal %MAE).
Config: `{"depth_source": "da2_metric", "depth_fusion": "sum", "d_model": 256, "n_layers": 3, "n_heads": 8, "ff_mult": 2, "dropout": 0.24786570235400504, "lr": 0.0002876888799999641, "weight_decay": 0.024889135043021027, "w_kcal": 0.32876038042072986, "w_dish": 0.8734700828873971, "epochs": 40, "batch_size": 32, "seed": 0}`

Each cell: dish-level MAE (%MAE = MAE / mean truth, as in the Nutrition5k paper, ± sd over 3 seeds).

## Model B alone (true ingredient list as queries)

| depth      | mass                  | kcal                     | fat                  | carb                 | protein              |
|:-----------|:----------------------|:-------------------------|:---------------------|:---------------------|:---------------------|
| da2_metric | 34.7 g (15.7% ± 0.7%) | 45.9 kcal (16.9% ± 0.5%) | 2.6 g (18.9% ± 0.2%) | 3.8 g (19.6% ± 0.4%) | 3.7 g (18.8% ± 0.6%) |
| none       | 35.2 g (15.9% ± 0.5%) | 47.1 kcal (17.4% ± 0.7%) | 2.6 g (18.7% ± 0.7%) | 3.9 g (20.0% ± 0.3%) | 3.8 g (19.2% ± 0.9%) |
| sensor     | 29.2 g (13.2% ± 0.1%) | 38.7 kcal (14.3% ± 0.2%) | 2.2 g (15.8% ± 0.3%) | 3.5 g (17.8% ± 0.2%) | 3.1 g (15.6% ± 0.2%) |

## Whole system (Model A's predicted ingredients as queries)

`other` gets the user's answer (true density); HIDDEN the train-average density.

| depth      | mass                  | kcal                     | fat                  | carb                 | protein              |
|:-----------|:----------------------|:-------------------------|:---------------------|:---------------------|:---------------------|
| da2_metric | 45.6 g (20.6% ± 0.4%) | 60.4 kcal (22.3% ± 0.3%) | 3.7 g (26.8% ± 0.5%) | 5.1 g (26.4% ± 0.5%) | 6.1 g (30.9% ± 1.1%) |
| none       | 46.3 g (20.9% ± 0.3%) | 61.9 kcal (22.8% ± 0.7%) | 3.8 g (27.6% ± 0.7%) | 5.3 g (27.4% ± 0.3%) | 6.0 g (30.6% ± 1.1%) |
| sensor     | 39.4 g (17.8% ± 0.4%) | 53.1 kcal (19.6% ± 0.5%) | 3.4 g (24.5% ± 0.6%) | 4.9 g (25.1% ± 0.6%) | 5.5 g (28.3% ± 1.5%) |

Model A used: `convnext_tiny_dinov3` (bce, lr 0.0001), mean val mAP 0.783.

## Optuna search

Trials by state: {'PRUNED': 32, 'COMPLETE': 28}. All trials: `optuna_trials.csv`.

![history](figures/optuna_history.png)

Parameter importance (fANOVA):

|              |   importance |
|:-------------|-------------:|
| w_kcal       |        0.778 |
| lr           |        0.09  |
| w_dish       |        0.072 |
| dropout      |        0.027 |
| weight_decay |        0.015 |
| n_layers     |        0.01  |
| d_model      |        0.006 |
| n_heads      |        0     |
| ff_mult      |        0     |
| depth_fusion |        0     |
| depth_source |        0     |

Top 5 trials:

|   number |   value |   params_d_model | params_depth_fusion   | params_depth_source   |   params_dropout |   params_ff_mult |   params_lr |   params_n_heads |   params_n_layers |   params_w_dish |   params_w_kcal |   params_weight_decay |
|---------:|--------:|-----------------:|:----------------------|:----------------------|-----------------:|-----------------:|------------:|-----------------:|------------------:|----------------:|----------------:|----------------------:|
|       54 |  0.1592 |              256 | sum                   | da2_metric            |           0.2479 |                2 |      0.0003 |                8 |                 3 |          0.8735 |          0.3288 |                0.0249 |
|       48 |  0.1594 |              256 | sum                   | da2_metric            |           0.1839 |                2 |      0.0003 |                8 |                 4 |          0.8186 |          0.3175 |                0.0657 |
|       41 |  0.1601 |              256 | sum                   | da2_metric            |           0.241  |                2 |      0.0003 |                8 |                 4 |          0.7653 |          0.3295 |                0.0319 |
|       42 |  0.1603 |              256 | sum                   | da2_metric            |           0.1907 |                2 |      0.0003 |                8 |                 3 |          0.8574 |          0.3294 |                0.0433 |
|       57 |  0.1605 |              256 | sum                   | da2_metric            |           0.1441 |                2 |      0.0003 |                8 |                 4 |          0.9226 |          0.3346 |                0.0581 |

