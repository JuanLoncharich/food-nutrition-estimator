# Leakage experiment: grouped vs naive random split (val, test untouched)

Same pool of dishes (our train + val), same recipe, retrained from scratch. Random split: 15% of dishes
held out per dish, seed 42. **284 of 411 held-out dishes (69%) have a scan
of the same physical plate in the training set** ("sibling"); the grouped split has none by construction.

## Model B: %MAE mass / kcal, mean of 3 seeds

Whole system = Model A's predicted ingredients as queries (`other` from the user's answer).

| depth      | queries       | grouped split   | random: all   | random: sibling   | random: no_sibling   |
|:-----------|:--------------|:----------------|:--------------|:------------------|:---------------------|
| da2_metric | Model B alone | 15.7% / 16.9%   | 11.8% / 13.6% | 10.9% / 13.2%     | 14.6% / 14.8%        |
| da2_metric | whole system  | 20.6% / 22.3%   | 13.2% / 17.2% | 12.8% / 17.2%     | 14.7% / 17.2%        |
| sensor     | Model B alone | 13.2% / 14.3%   | 10.3% / 11.9% | 9.3% / 11.6%      | 13.6% / 12.7%        |
| sensor     | whole system  | 17.8% / 19.6%   | 12.0% / 15.8% | 11.5% / 15.8%     | 13.6% / 15.8%        |

## Model A: val mAP

|                            |   mAP |
|:---------------------------|------:|
| grouped split (val)        | 0.794 |
| random split, all val_rnd  | 0.93  |
| random split, with sibling | 0.967 |
| random split, no sibling   | 0.897 |

References (other splits, not directly comparable): DPF-Nutrition 10.6% / 14.7%; RGB-D Nutrition
(Shao 2023) 10.8% / 15.0%; Thames 2021 depth as 4th channel 18.9% / 18.8%, volume scalar 13.7% / 16.5%.

