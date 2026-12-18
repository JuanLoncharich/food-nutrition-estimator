# Model B with name queries on Nutrition5k + Smart24Food Atlas (val)

Pretrained (not fine-tuned) ConvNeXt-T DINOv3 tokens, no depth, best Optuna config, SigLIP 2 name
queries. Atlas split by food: 86 foods (397 photos) held out of every
evaluation run, so atlas numbers are for Argentine foods never seen in training.

- `n5k_only`: trained on Nutrition5k only (no Argentine data).
- `eval`: Nutrition5k + atlas (held-out foods excluded). Mean of seeds 0 and 1.
- `final`: Nutrition5k + every atlas photo (no atlas held out, so only its Nutrition5k numbers mean anything).

Columns: Nutrition5k val dish %MAE (true ingredient list as queries); atlas held-out per-photo grams
%MAE, kcal %MAE, median absolute % error, share of photos within ±25%, and the mean Spearman
correlation between predicted and true grams inside each portion series (does more food give more grams?).

| run      |   best_epoch |   train_size |   n5k mass |   n5k kcal |   atlas grams_pmae |   atlas kcal_pmae |   atlas median_ape |   atlas within_25pct |   atlas series_spearman |   atlas n_series |
|:---------|-------------:|-------------:|-----------:|-----------:|-------------------:|------------------:|-------------------:|---------------------:|------------------------:|-----------------:|
| eval     |         30   |         4411 |     0.1445 |     0.1476 |             0.234  |            0.2802 |             0.2274 |               0.5428 |                  0.9914 |               67 |
| final    |         24   |         4808 |     0.139  |     0.1502 |           nan      |          nan      |           nan      |             nan      |                nan      |              nan |
| n5k_only |         32.5 |         2326 |     0.134  |     0.139  |             0.5861 |            0.7312 |             0.5218 |               0.194  |                  0.9678 |               67 |

Held-out atlas foods: Albahaca picada cruda; Almendra picada; Almendras picadas tostadas; Arroz con leche; Arroz integral salteado con aceite y sal; Arveja, semilla seca entera / partida, hervida; Avellana picada; Avena tostada; Avena, cruda; Banana; Batatas fritas con sal en cubos; Brownie (panadería); Brócoli arbolito salteado con aceite y sal; Brócoli picado crudo; Brócoli picado hervido; Brócoli salteado con aceite y sal; Caballa, enlatada; Canelón con salsa blanca, relleno de pollo y ricota; Carne de pollo - Ala con piel horno/parrilla; Carne de pollo - Ala o pechuga hervida desmenuzada; Carne de pollo - Pata con piel horno/parrilla; Carne de pollo - Patamuslo sin piel frito; Carne de pollo - Patamuslo sin piel hervido; Carne vacuna -  Carne picada común hervida; Carne vacuna - Lomo horno/parrilla; Cebolla hervida; Cebolla picada en juliana salteada con sal y aceite; Cereal desayuno, bolitas de chocolate; Champignones, enlatados; Cheesecake (panadería / confitería); Chipá; Choclo fresco, desgranado hervido; Coliflor picado hervido; Coliflor, hervido; Compota de frutas desecadas; Cucurucho / cubanito; Ensalada de tomate, lechuga y cebolla; Espinaca hoja salteada con sal y aceite; Filet de pescados de río, Tararira a la plancha; Galletita de agua tipo Granix sandwich …

