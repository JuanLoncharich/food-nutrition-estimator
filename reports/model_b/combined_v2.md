# Combined Model B v2: name variants + absent-food queries (val)

`base`: canonical names only. `v2`: random name variant per query + 2 absent foods (0 g) per sample.
`final`: v2 on all atlas photos (its atlas numbers include trained photos: only n5k and absent rows count).
Atlas = held-out foods never trained on (except `final`). Mean of seeds 0 and 1.

- `atlas full` / `atlas short`: grams %MAE with the full atlas name vs its shortest variant.
- `absent: mean g`: grams predicted for 2 foods that are not in the photo (should be ~0).
- `present moved by absent`: how much the answers for present foods change when absent queries are added.

|                                   |   base |   final |   final_neg |    neg |     v2 |
|:----------------------------------|-------:|--------:|------------:|-------:|-------:|
| best_epoch                        | 23.5   |  21     |      25     | 33     | 14     |
| n5k mass                          |  0.145 |   0.175 |       0.14  |  0.145 |  0.199 |
| n5k kcal                          |  0.158 |   0.193 |       0.154 |  0.155 |  0.226 |
| n5k absent: mean g                | 50.995 |   1.952 |       1.809 |  1.715 |  2.117 |
| n5k absent: share < 5 g           |  0.116 |   0.928 |       0.939 |  0.938 |  0.935 |
| n5k present moved by absent (%)   |  0.079 |   0.152 |       0.039 |  0.034 |  0.168 |
| atlas absent: mean g              | 59.006 |   0.65  |       1.416 |  4.878 |  6.437 |
| atlas absent: share < 5 g         |  0.142 |   0.985 |       0.976 |  0.921 |  0.902 |
| atlas present moved by absent (%) |  0.069 |   0.321 |       0.041 |  0.102 |  0.313 |
| atlas full grams_pmae             |  0.22  | nan     |     nan     |  0.207 |  0.281 |
| atlas full within_25pct           |  0.559 | nan     |     nan     |  0.615 |  0.492 |
| atlas full series_spearman        |  0.986 | nan     |     nan     |  0.984 |  0.929 |
| atlas short grams_pmae            |  0.22  | nan     |     nan     |  0.206 |  0.281 |
| atlas short within_25pct          |  0.555 | nan     |     nan     |  0.617 |  0.485 |

