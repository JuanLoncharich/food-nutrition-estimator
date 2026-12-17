# Splits

## Incremental-scan groups (plates)

- 5006 dishes -> 2594 plates; plate size: median 1, mean 1.93, max 8
- plates of size 1: 1421, size 2-5: 1112, size > 5: 61
- plates that span both official depth_train and depth_test: 9 ['dish_1556575124', 'dish_1557862384', 'dish_1558110245', 'dish_1558641200', 'dish_1558717604', 'dish_1559844458', 'dish_1559934477', 'dish_1561662926', 'dish_1564160043']
  (either heuristic false positives or small leaks in the official split; test is kept untouched)

## Why group?

With a naive per-dish random 15% val split of the train pool, **71% of val dishes** would have a scan of the same physical plate in train (mean over 20 seeds). The grouped split has 0% by construction.

## Result

- official depth_train: 2758 ids; usable (metadata + readable RGB-D): 2754
- removed: 15 scans of plates that also appear in test; 1 untrustworthy label(s): {'dish_1560974769': '2,991 g of white rice next to 1-25 g ingredients; true amount unknown'}
- train: 2326 dishes, val: 412 dishes (15.0%), from 1353 plates, seed 42
- test: 507 dishes (official, untouched); 0 of them lack usable RGB-D
- test_cafe2: 228 dishes (cafe2 with usable RGB-D; out-of-distribution test, totals recomputed from ingredients)

## Sanity: are train and val alike?

|                          |   train |   val |
|:-------------------------|--------:|------:|
| ('total_kcal', 'mean')   |   251.3 | 271.2 |
| ('total_mass_g', 'mean') |   216.8 | 221.5 |
| ('num_ingrs', 'mean')    |     7.3 |   7.8 |
| ('total_kcal', '50%')    |   206.7 | 226.6 |
| ('total_mass_g', '50%')  |   179   | 184   |
| ('num_ingrs', '50%')     |     4   |   5   |
| ('total_kcal', 'std')    |   206.2 | 228.3 |
| ('total_mass_g', 'std')  |   153.5 | 157.8 |
| ('num_ingrs', 'std')     |     6.9 |   7.1 |
