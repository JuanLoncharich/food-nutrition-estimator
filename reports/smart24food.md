# Smart24Food Atlas: what is in it (exploration)

Source: Smart24Food Atlas, Universidad Adventista del Plata (Contreras-Guillén et al., PLoS One 2026,
doi 10.1371/journal.pone.0359331). Original material under CC BY 4.0
(https://smart24food.uap.edu.ar/atlas/license/es.html); photos of branded products are not relicensed.
Data taken from the Windows build of the app (assets only, nothing executed); its database is
byte-identical to the web app's.

## Size

- 3982 (food, portion) rows over 885 foods; **3255 unique photos**,
  all present on disk: True; every photo has a single weight in grams (no conflicts).
- Photos shared by several foods (same image, e.g. one empanada for 11 fillings): 433 photos used by 1160 foods.
- Resolution: 2880 x 1840 px (median); modes {'RGB': 2688, 'P': 567}.
- Weights: median 55 g, range 0.1-890 g.
- Energy density available for 100% of photos.

## What we can use

- Excluded: branded categories (256 photos) and spoon/ladle shots (531 photos: a utensil cut out on white, not a plate).
- **Usable photos: 2501**, of 584 representative foods.
- **Portion series** (same food and utensil, >= 3 weights): **395 series, 1887 photos**. Standardized recipes among them: 69.

Photos by utensil:

| utensil             |   photos |   usable |
|:--------------------|---------:|---------:|
| Plato playo grande  |     1144 |     1144 |
| Bowl                |      433 |      363 |
| Unidad mediana      |      298 |      286 |
| Plato hondo         |      258 |      258 |
| Cuchara sopera      |      178 |        0 |
| Unidad chica        |      162 |      154 |
| Unidad grande       |      157 |      151 |
| Taza grande         |      141 |      126 |
| Cucharón chico      |      123 |        0 |
| Unidad/pote         |      116 |       19 |
| Cuchara tipo postre |      103 |        0 |
| Cuchara tipo té     |       58 |        0 |
| Cuchara tipo café   |       50 |        0 |
| Cucharón grande     |       19 |        0 |
| Plato playo mediano |       15 |        0 |

## Standardized recipes (Argentine dishes) with their portion weights (g)

| series                                                                                 | grams                  |
|:---------------------------------------------------------------------------------------|:-----------------------|
| Arroz con leche | Bowl                                                                 | 80, 160, 240, 320, 400 |
| Arroz con leche | Plato hondo                                                          | 90, 180, 270, 360, 450 |
| Arroz con leche | Taza grande                                                          | 75, 150, 225, 300      |
| Bizcochuelo simple | Unidad chica                                                      | 17                     |
| Bizcochuelo simple | Unidad grande                                                     | 60                     |
| Bizcochuelo simple | Unidad mediana                                                    | 56                     |
| Bomba de papa | Unidad mediana                                                         | 136                    |
| Canelón con salsa blanca, relleno de pollo y ricota | Unidad mediana                   | 200                    |
| Canelón con salsa blanca, relleno de verduras y ricota | Unidad mediana                | 210                    |
| Canelón con salsa blanca, relleno verduras y tofu 100% origen vegetal | Unidad mediana | 210                    |
| Canelón con salsa roja, relleno de carne  | Unidad mediana                             | 142                    |
| Canelón con salsa roja, relleno de soja 100% origen vegetal | Unidad mediana           | 142                    |
| Compota de frutas desecadas | Bowl                                                     | 50, 100                |
| Compota de frutas frescas | Bowl                                                       | 50, 100                |
| Empanada con relleno de carne | Unidad mediana                                         | 95                     |
| Empanada frita con relleno de carne | Unidad mediana                                   | 95                     |
| Ensalada de frutas (kiwi, mandarina, manzana) | Bowl                                   | 40, 110, 180, 250, 320 |
| Ensalada de tomate, lechuga y cebolla | Plato playo grande                             | 50, 95, 140, 185, 230  |
| Ensalada de zanahoria, lechuga y tomate | Plato playo grande                           | 50, 95, 140, 185, 230  |
| Ensalada rusa | Plato playo grande                                                     | 60, 120, 180, 240, 300 |
| Estofado | Plato hondo                                                                 | 110, 220, 330          |
| Galleta de avena | Unidad chica                                                        | 17                     |
| Galleta de avena | Unidad grande                                                       | 56                     |
| Galleta de avena | Unidad mediana                                                      | 38                     |
| Guiso con carne y cereales | Plato hondo                                               | 110, 220, 330          |
| Guiso con cereales y legumbres | Plato hondo                                           | 110, 220, 330          |
| Guiso con cereales | Plato hondo                                                       | 110, 220, 330          |
| Guiso con legumbres | Plato hondo                                                      | 110, 220, 330          |
| Locro | Bowl                                                                           | 120, 240, 360          |
| Locro | Plato hondo                                                                    | 200, 320, 440          |
| Milanesa a caballo de carne vacuna rebozada frita  | Unidad mediana                    | 324                    |
| Milanesa a la napolitana de carne vacuna rebozada frita  | Unidad mediana              | 324                    |
| Panqueque | Unidad mediana                                                             | 68                     |
| Pastafrola | Unidad chica                                                              | 30                     |
| Pastafrola | Unidad grande                                                             | 126                    |
| Pastafrola | Unidad mediana                                                            | 104                    |
| Pastel de papa relleno con carne | Unidad grande                                       | 370                    |
| Pastel de papa relleno con carne | Unidad mediana                                      | 210                    |
| Pastel de papa relleno con soja | Unidad grande                                        | 395                    |
| Pastel de papa relleno con soja | Unidad mediana                                       | 220                    |
| Pizza con aceituna | Unidad mediana                                                    | 80                     |
| Pizza con huevo duro | Unidad mediana                                                  | 90                     |
| Pizza con jamón de cerdo | Unidad mediana                                              | 85                     |
| Pizza con jamón de pechuga de pollo | Unidad mediana                                   | 85                     |
| Pizza con morrón | Unidad mediana                                                      | 80                     |
| Pizza con pastrón | Unidad mediana                                                     | 85                     |
| Pizza con queso roquefort | Unidad mediana                                             | 85                     |
| Pizza con rodajas de tomate | Unidad mediana                                           | 85                     |
| Pizza muzzarella | Unidad mediana                                                      | 70                     |
| Puchero | Plato hondo                                                                  | 261, 444, 680          |
| Ribel | Unidad chica                                                                   | 32                     |
| Ribel | Unidad grande                                                                  | 117                    |
| Ribel | Unidad mediana                                                                 | 87                     |
| Salsa Blanca | Plato hondo                                                             | 40, 80, 120, 160, 200  |
| Salsa de tomate para pizza | Plato hondo                                               | 70, 140, 210           |
| Salsa roja con carne | Plato hondo                                                     | 70, 140, 210           |
| Salsa roja con soja texturizada | Plato hondo                                          | 70, 140, 210           |
| Salsa roja sin carne | Plato hondo                                                     | 70, 140, 210           |
| Sopa de cereales | Plato hondo                                                         | 110, 220, 330          |
| Sopa de verduras y carne | Plato hondo                                                 | 110, 220, 330          |
| Sopa de verduras y cereales (Arroz y Fideos) | Plato hondo                             | 110, 220, 330          |
| Sopa de verduras y cereales (Avena y Sémola) | Plato hondo                             | 110, 220, 330          |
| Sopa de verduras | Plato hondo                                                         | 110, 220, 330          |
| Tarta de atún y  huevo | Plato playo grande                                            | 80, 160, 315, 630      |
| Tarta de carne picada y huevo | Plato playo grande                                     | 80, 160, 315, 630      |
| Tarta de hortalizas con huevo | Plato playo grande                                     | 110, 220, 445, 890     |
| Tarta de hortalizas con salsa blanca | Plato playo grande                              | 106, 212, 425, 850     |
| Tarta de soja texturizada y huevo | Plato playo grande                                 | 75, 150, 305, 610      |
| Tortilla de hortalizas | Plato playo grande                                            | 60, 120, 240, 480      |

## Examples

Guiso con carne y cereales | Plato hondo:

![series](figures/smart24food_series_0.png)

Ensalada rusa | Plato playo grande:

![series](figures/smart24food_series_1.png)

Single-unit dishes:

![dishes](figures/smart24food_dishes.png)

