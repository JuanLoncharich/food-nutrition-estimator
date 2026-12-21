# Nutrient lookup by food name

Old: 1127 stored names (foods with photos). New: 1617 names (all generic Smart24Food foods + synonyms + Nutrition5k). `tune` chose the weights; `check` was not used.

| set   |   old ok |   new ok |   new top-3 ok |
|:------|---------:|---------:|---------------:|
| tune  |     0.57 |     0.87 |           0.97 |
| check |     0.61 |     0.94 |           1    |

| set   | query                         | old                                                 | old ok   | new                                               | new ok   | new top-3 ok   |
|:------|:------------------------------|:----------------------------------------------------|:---------|:--------------------------------------------------|:---------|:---------------|
| tune  | café con leche                | Arroz con leche                                     | False    | Café con leche listo para tomar                   | True     | True           |
| tune  | huevo picado                  | Pizza con huevo duro                                | False    | Huevo frito con sal                               | False    | True           |
| tune  | huevo duro                    | Pizza con huevo duro                                | False    | Huevo de gallina, entero, hervido                 | True     | True           |
| tune  | tomate                        | Salsa de tomate para pizza                          | False    | Tomate en rodajas crudo                           | True     | True           |
| tune  | fideos con huevo              | Pizza con huevo duro                                | False    | Fideos frescos, al huevo, hervidos                | True     | True           |
| tune  | fideos                        | Fideos secos, fortificados, hervidos                | True     | Fideos secos, hervidos                            | True     | True           |
| tune  | fideos fríos con mayonesa     | Tarta de hortalizas con salsa blanca                | False    | Fideos secos, hervidos                            | True     | True           |
| tune  | milanesa de carne             | Milanesa de carne vacuna rebozada frita             | True     | Milanesa de carne vacuna rebozada frita           | True     | True           |
| tune  | pechuga de pollo a la plancha | Pollo, pechuga sin piel horno/parrilla              | True     | Pollo, pechuga sin piel horno/parrilla            | True     | True           |
| tune  | lechuga                       | Lechuga picada cruda                                | True     | Lechuga picada cruda                              | True     | True           |
| tune  | palta                         | avocado                                             | True     | Palta en rodajas                                  | True     | True           |
| tune  | tostadas de pan integral      | Pan de miga integral                                | True     | Tostadas integrales                               | True     | True           |
| tune  | zanahoria rallada             | Zanahoria rallada cruda                             | True     | Zanahoria rallada cruda                           | True     | True           |
| tune  | choclo asado                  | corn on the cob                                     | True     | Choclo, hervido entero (peso desgranado)          | True     | True           |
| tune  | carne asada                   | Carne de cerdo - Tira de costillas asada            | False    | Carne vacuna - Asado horno/parrilla               | True     | True           |
| tune  | filet de merluza rebozado     | Filet de pescado de mar, merluza a la plancha       | True     | Filet de pescado de mar, merluza a la plancha     | True     | True           |
| tune  | torta de chocolate            | chocolate cake                                      | True     | Torta frita                                       | False    | True           |
| tune  | salsa de tomate               | Salsa de tomate para pizza                          | True     | Salsa de tomate para pizza                        | True     | True           |
| tune  | arroz blanco                  | white rice                                          | False    | Arroz blanco, hervido                             | True     | True           |
| tune  | puré de papa                  | Palta en puré                                       | False    | Palta en puré                                     | False    | False          |
| tune  | empanada de carne             | Empanada con relleno de carne                       | True     | empanadas                                         | False    | True           |
| tune  | mate cocido                   | Jamón cocido                                        | False    | Mate cocido                                       | True     | True           |
| tune  | medialuna                     | croissants                                          | False    | Facturas simples (Medialuna dulce)                | True     | True           |
| tune  | dulce de leche                | Dulce de leche                                      | True     | Dulce de leche                                    | True     | True           |
| tune  | banana                        | banana                                              | True     | banana                                            | True     | True           |
| tune  | manzana                       | Manzana sin piel                                    | True     | Manzana sin piel                                  | True     | True           |
| tune  | ensalada de lechuga y tomate  | Ensalada de tomate, lechuga y cebolla               | True     | Ensalada de tomate, lechuga y cebolla             | True     | True           |
| tune  | cebolla salteada              | Cebolla picada en juliana salteada con sal y aceite | True     | Cebolla picada en cubos salteada con sal y aceite | True     | True           |
| tune  | espinaca                      | spinach (raw)                                       | False    | Espinaca, hoja, cruda                             | True     | True           |
| tune  | lentejas                      | lentils                                             | False    | Lentejas, hervidas                                | True     | True           |
| check | asado de tira                 | Carne de cerdo - Tira de costillas asada            | True     | Carne de cerdo - Tira de costillas asada          | True     | True           |
| check | pollo al horno                | Carne de pollo - Pata sin piel horno/parrilla       | True     | Pollo sin piel horno/parrilla                     | True     | True           |
| check | arroz con leche               | Arroz con leche                                     | True     | Arroz con leche                                   | True     | True           |
| check | queso cremoso                 | Queso Muzzarella                                    | False    | Queso Cremoso                                     | True     | True           |
| check | yogur                         | yogurt                                              | True     | Yogur entero natural                              | True     | True           |
| check | leche                         | Crema de leche                                      | False    | Leche entera fluida, deslactosada,                | True     | True           |
|       |                               |                                                     |          | fortificada con vitaminas A y D                   |          |                |
| check | ravioles                      | ravioli                                             | False    | ravioli                                           | False    | True           |
| check | ñoquis                        | gnocchi                                             | False    | Ñoquis de papa frescos, artesanal, hervidos       | True     | True           |
| check | chorizo                       | sausage                                             | False    | Chorizo horno/parrilla                            | True     | True           |
| check | vacío                         | Carne vacuna - Vacío hervido                        | True     | Carne vacuna - Vacío hervido                      | True     | True           |
| check | guiso de lentejas             | Guiso con legumbres                                 | True     | Guiso con legumbres                               | True     | True           |
| check | pizza de muzzarella           | Pizza muzzarella                                    | True     | Pizza muzzarella                                  | True     | True           |
| check | flan                          | cheesecake                                          | False    | Flan envasado listo para consumir                 | True     | True           |
| check | galletitas de agua            | Galletitas dulces rellenas bañadas en chocolate     | False    | Galletitas de agua, PROMEDIO                      | True     | True           |
| check | huevo frito                   | Huevo frito con sal                                 | True     | Huevo frito con sal                               | True     | True           |
| check | pescado                       | Filet de pescado de mar, merluza a la plancha       | True     | Carne de pescado - Filet de Río cocido            | True     | True           |
| check | hamburguesa                   | Hamburguesa de carne vacuna cocida                  | True     | Hamburguesa de carne vacuna cocida                | True     | True           |
| check | nueces                        | walnuts                                             | True     | Nuez picada                                       | True     | True           |
