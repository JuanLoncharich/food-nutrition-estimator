# Model B end to end (val)

Backbone unfrozen and trained for grams, warm-started from the selected Model A and the frozen-feature
Model B of the same depth source and seed (LP-FT). Same Model B config and loss as the best Optuna
trial; layer-wise LR decay on the backbone; aux = weight of the ingredient BCE kept as a second task.
Selection on val by the objective with true ingredients (as in the Optuna search). Test untouched.

## Stage 1: LR and auxiliary loss (da2_metric, seed 0)

|     lr |   aux |   best_epoch |   val_map_own |   true_q/mass_pmae |   true_q/kcal_pmae |   true_q/objective |   pred_q/mass_pmae |   pred_q/kcal_pmae |   minutes |
|-------:|------:|-------------:|--------------:|-------------------:|-------------------:|-------------------:|-------------------:|-------------------:|----------:|
| 0.0001 |     0 |           23 |        0.6857 |             0.144  |             0.1555 |             0.1497 |             0.1976 |             0.2139 |    8.4709 |
| 3e-05  |     0 |           20 |        0.7544 |             0.1443 |             0.1556 |             0.1499 |             0.1925 |             0.2121 |    8.427  |
| 3e-05  |     1 |           27 |        0.764  |             0.145  |             0.1565 |             0.1508 |             0.1967 |             0.2146 |    8.4479 |
| 0.0001 |     1 |           23 |        0.7691 |             0.1466 |             0.1586 |             0.1526 |             0.1991 |             0.2167 |    8.4699 |

Chosen: lr 0.0001, aux 0.

## Frozen features (before) vs end to end (after), %MAE ± sd over seeds

`true_q` = Model B alone (true ingredient list); `pred_q` = whole system with the frozen Model A's
predicted ingredients; `pred_q_own` = whole system with the end-to-end network's own ingredient head
(thresholds tuned on val). `other` gets the user's answer in every whole-system row.

### Before: frozen features (reports/model_b/final.md)

| depth      | true_q/mass_pmae   | true_q/kcal_pmae   | pred_q/mass_pmae   | pred_q/kcal_pmae   |   seeds |
|:-----------|:-------------------|:-------------------|:-------------------|:-------------------|--------:|
| da2_metric | 15.7% ± 0.7%       | 16.9% ± 0.5%       | 20.6% ± 0.4%       | 22.3% ± 0.3%       |       3 |
| none       | 15.9% ± 0.5%       | 17.4% ± 0.7%       | 20.9% ± 0.3%       | 22.8% ± 0.7%       |       3 |
| sensor     | 13.2% ± 0.1%       | 14.3% ± 0.2%       | 17.8% ± 0.4%       | 19.6% ± 0.5%       |       3 |

### After: end to end

| depth      | true_q/mass_pmae   | true_q/kcal_pmae   | pred_q/mass_pmae   | pred_q/kcal_pmae   |   seeds |
|:-----------|:-------------------|:-------------------|:-------------------|:-------------------|--------:|
| da2_metric | 14.4% ± 0.1%       | 15.2% ± 0.3%       | 19.9% ± 0.1%       | 21.4% ± 0.2%       |       3 |
| none       | 14.4% ± 0.4%       | 15.3% ± 0.3%       | 19.9% ± 0.3%       | 21.2% ± 0.4%       |       3 |
| sensor     | 12.3% ± 0.1%       | 13.0% ± 0.5%       | 17.4% ± 0.3%       | 19.0% ± 0.0%       |       3 |

