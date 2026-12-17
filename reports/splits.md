# Splits

## Incremental-scan groups (plates)

- 5006 dishes -> 2594 plates; plate size: median 1, mean 1.93, max 8
- plates of size 1: 1421, size 2-5: 1112, size > 5: 61
- plates that span both official depth_train and depth_test: 9 ['dish_1556575124', 'dish_1557862384', 'dish_1558110245', 'dish_1558641200', 'dish_1558717604', 'dish_1559844458', 'dish_1559934477', 'dish_1561662926', 'dish_1564160043']
  (either heuristic false positives or small leaks in the official split; test is kept untouched)

## Why group?

With a naive per-dish random 15% val split of the train pool, **72% of val dishes** would have a scan of the same physical plate in train (mean over 20 seeds). The grouped split has 0% by construction.

## Result

- official depth_train: 2758 ids; usable (metadata + readable RGB-D): 2754
- train: 2340 dishes, val: 414 dishes (15.0%), from 1361 plates, seed 42
- test: 507 dishes (official, untouched); 0 of them lack usable RGB-D

## Sanity: are train and val alike?

|                          |   train |   val |
|:-------------------------|--------:|------:|
| ('total_kcal', 'mean')   |   257.8 | 238.3 |
| ('total_mass_g', 'mean') |   219.2 | 211.6 |
| ('num_ingrs', 'mean')    |     7.5 |   6.5 |
| ('total_kcal', '50%')    |   213.8 | 182.9 |
| ('total_mass_g', '50%')  |   184   | 162.5 |
| ('num_ingrs', '50%')     |     4   |   4   |
| ('total_kcal', 'std')    |   223.1 | 208.2 |
| ('total_mass_g', 'std')  |   161.9 | 170   |
| ('num_ingrs', 'std')     |     7   |   6.4 |
