# Zoom test: does the model read size from pixels?

397 held-out atlas photos (foods never trained on), model `runs/combined_v2/base_s0`, query = the atlas name.

|   zoom |   gramos / gramos a escala original (mediana) |   si leyera área (s²) |   si leyera volumen (s³) |   %MAE contra el peso real |
|-------:|----------------------------------------------:|----------------------:|-------------------------:|---------------------------:|
|   0.6  |                                         0.688 |                 0.36  |                    0.216 |                      0.407 |
|   0.8  |                                         0.86  |                 0.64  |                    0.512 |                      0.268 |
|   1    |                                         1     |                 1     |                    1     |                      0.212 |
|   1.25 |                                         1.233 |                 1.562 |                    1.953 |                      0.31  |
|   1.5  |                                         1.463 |                 2.25  |                    3.375 |                      0.467 |
|   2    |                                         1.978 |                 4     |                    8     |                      0.933 |

Median ratio by utensil (zoom 0.6 and 2):

| utensil            |   0.6 |   2.0 |
|:-------------------|------:|------:|
| Bowl               |  0.66 |  1.82 |
| Plato hondo        |  0.76 |  1.95 |
| Plato playo grande |  0.64 |  1.98 |
| Taza grande        |  0.66 |  1.75 |
| Unidad chica       |  0.69 |  2.85 |
| Unidad grande      |  0.7  |  2.21 |
| Unidad mediana     |  0.73 |  2.35 |
