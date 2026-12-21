# Combined Model B v2: name variants + absent-food queries (val)

`base`: canonical names only. `v2`: random name variant per query + 2 absent foods (0 g) per sample.
`final`: v2 on all atlas photos (its atlas numbers include trained photos: only n5k and absent rows count).
Atlas = held-out foods never trained on (except `final`). Mean of seeds 0 and 1.

- `atlas full` / `atlas short`: grams %MAE with the full atlas name vs its shortest variant.
- `absent: mean g`: grams predicted for 2 foods that are not in the photo (should be ~0).
- `present moved by absent`: how much the answers for present foods change when absent queries are added.
- `neglog` / `negmix`: `neg` with all / half of the per-ingredient loss in log grams (offset 10 g).
- `bias <size>`: median of pred/true - 1 for portions of that true size (atlas photos, Nutrition5k ingredients).
- `calib. pred <size>`: sum pred / sum true - 1 for portions the model *predicted* in that size (0 = calibrated).

|                                   |   base |   final |   final_neg |    neg |   neglog |   negmix |     v2 |
|:----------------------------------|-------:|--------:|------------:|-------:|---------:|---------:|-------:|
| best_epoch                        | 23.5   |  21     |      25     | 33     |   32     |   26.5   | 14     |
| n5k mass                          |  0.145 |   0.175 |       0.14  |  0.145 |    0.144 |    0.144 |  0.199 |
| n5k kcal                          |  0.158 |   0.193 |       0.154 |  0.155 |    0.161 |    0.161 |  0.226 |
| n5k absent: mean g                | 50.995 |   1.952 |       1.809 |  1.715 |    1.616 |    1.821 |  2.117 |
| n5k absent: share < 5 g           |  0.116 |   0.928 |       0.939 |  0.938 |    0.954 |    0.936 |  0.935 |
| n5k present moved by absent (%)   |  0.079 |   0.152 |       0.039 |  0.034 |    0.031 |    0.036 |  0.168 |
| atlas absent: mean g              | 59.006 |   0.65  |       1.416 |  4.878 |    5.052 |    4.337 |  6.437 |
| atlas absent: share < 5 g         |  0.142 |   0.985 |       0.976 |  0.921 |    0.925 |    0.936 |  0.902 |
| atlas present moved by absent (%) |  0.069 |   0.321 |       0.041 |  0.102 |    0.117 |    0.105 |  0.313 |
| atlas full grams_pmae             |  0.22  | nan     |     nan     |  0.207 |    0.209 |    0.218 |  0.281 |
| atlas full within_25pct           |  0.559 | nan     |     nan     |  0.615 |    0.613 |    0.593 |  0.492 |
| atlas full series_spearman        |  0.986 | nan     |     nan     |  0.984 |    0.984 |    0.984 |  0.929 |
| atlas short grams_pmae            |  0.22  | nan     |     nan     |  0.206 |    0.212 |    0.218 |  0.281 |
| atlas short within_25pct          |  0.555 | nan     |     nan     |  0.617 |    0.607 |    0.589 |  0.485 |
| atlas bias 0-30 g                 |  0.391 | nan     |     nan     |  0.061 |    0.14  |    0.124 | -0.005 |
| atlas %MAE 0-30 g                 |  0.519 | nan     |     nan     |  0.374 |    0.454 |    0.451 |  0.515 |
| atlas calib. pred 0-30 g          | -0.004 | nan     |     nan     | -0.149 |   -0.073 |   -0.137 | -0.34  |
| atlas bias 30-100 g               |  0.033 | nan     |     nan     | -0.009 |    0.022 |    0.048 | -0.127 |
| atlas %MAE 30-100 g               |  0.275 | nan     |     nan     |  0.227 |    0.237 |    0.238 |  0.266 |
| atlas calib. pred 30-100 g        |  0.033 | nan     |     nan     | -0.048 |    0.019 |    0.011 | -0.162 |
| atlas bias 100-250 g              | -0.022 | nan     |     nan     | -0.057 |   -0.053 |   -0.035 | -0.174 |
| atlas %MAE 100-250 g              |  0.157 | nan     |     nan     |  0.175 |    0.162 |    0.172 |  0.246 |
| atlas calib. pred 100-250 g       |  0.041 | nan     |     nan     | -0.024 |   -0.004 |   -0.025 | -0.151 |
| atlas bias >250 g                 | -0.135 | nan     |     nan     | -0.164 |   -0.137 |   -0.192 | -0.347 |
| atlas %MAE >250 g                 |  0.183 | nan     |     nan     |  0.205 |    0.208 |    0.243 |  0.359 |
| atlas calib. pred >250 g          | -0.088 | nan     |     nan     | -0.066 |   -0.069 |   -0.078 | -0.222 |
| n5k ingr. bias 0-30 g             | -0.073 | nan     |     nan     | -0.059 |   -0.089 |    0     | -0.283 |
| n5k ingr. %MAE 0-30 g             |  0.518 | nan     |     nan     |  0.481 |    0.469 |    0.493 |  0.556 |
| n5k ingr. calib. pred 0-30 g      | -0.26  | nan     |     nan     | -0.281 |   -0.308 |   -0.27  | -0.49  |
| n5k ingr. bias 30-100 g           |  0.037 | nan     |     nan     | -0.009 |    0.03  |    0.026 | -0.114 |
| n5k ingr. %MAE 30-100 g           |  0.279 | nan     |     nan     |  0.297 |    0.3   |    0.304 |  0.338 |
| n5k ingr. calib. pred 30-100 g    |  0.01  | nan     |     nan     | -0.02  |    0.011 |    0.011 | -0.094 |
| n5k ingr. bias 100-250 g          | -0.077 | nan     |     nan     | -0.047 |   -0.073 |   -0.062 | -0.187 |
| n5k ingr. %MAE 100-250 g          |  0.19  | nan     |     nan     |  0.184 |    0.199 |    0.191 |  0.252 |
| n5k ingr. calib. pred 100-250 g   |  0.027 | nan     |     nan     |  0.054 |    0.049 |    0.048 | -0.038 |
| n5k ingr. bias >250 g             | -0.098 | nan     |     nan     | -0.052 |   -0.058 |   -0.057 | -0.085 |
| n5k ingr. %MAE >250 g             |  0.188 | nan     |     nan     |  0.181 |    0.193 |    0.192 |  0.229 |
| n5k ingr. calib. pred >250 g      |  0.023 | nan     |     nan     |  0.067 |    0.073 |    0.062 |  0.073 |

