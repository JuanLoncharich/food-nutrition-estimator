# Integrity check (overhead RGB-D)

- dishes with metadata: 5006
- overhead folders: 3490
- dishes with both: 3490
- metadata but no overhead folder: 1516 (cafe1 1506, cafe2 10). Expected: the README says overhead RGB-D exists only 'when available'.
- overhead folder but no metadata: 0 []
- folders missing rgb.png or depth_raw.png: 0 []
- images that fail to decode: 1 [['dish_1564159636', "UnidentifiedImageError: cannot identify image file 'data/raw/nutrition5k/imagery/realsense_overhead/dish_1564159636/depth_raw.png'"]]
- near-blank RGB (pixel std < 5): 0 []
- depth maps >= 99% zeros: 0 []
- exact duplicate rgb.png (same MD5): 0 files

## Image formats

|   rgb_w |   rgb_h | rgb_mode   |   depth_w |   depth_h | depth_dtype   |   dishes |
|--------:|--------:|:-----------|----------:|----------:|:--------------|---------:|
|     640 |     480 | RGB        |       640 |       480 | uint16        |     3489 |
|     640 |     480 | RGB        |       nan |       nan | nan           |        1 |

## Depth statistics (metres, valid pixels only)

|       |   depth_zero_frac |   depth_min_m |   depth_median_m |   depth_max_m |
|:------|------------------:|--------------:|-----------------:|--------------:|
| count |          3489     |      3489     |         3489     |      3489     |
| mean  |             0.169 |         0.3   |            0.369 |         2.069 |
| std   |             0.059 |         0.026 |            0.026 |         1.935 |
| min   |             0.076 |         0.032 |            0.036 |         0.043 |
| 25%   |             0.13  |         0.282 |            0.352 |         0.563 |
| 50%   |             0.153 |         0.304 |            0.357 |         1.138 |
| 75%   |             0.181 |         0.319 |            0.4   |         3.325 |
| max   |             0.462 |         0.352 |            0.409 |         6.554 |

## Official depth splits vs what we have

- official depth_train: 2758 ids; with metadata 2758, with overhead imagery 2755, broken 1
- official depth_test: 507 ids; with metadata 507, with overhead imagery 507, broken 0
- usable dishes in neither depth split: 228 (by cafe: {2: 228})
