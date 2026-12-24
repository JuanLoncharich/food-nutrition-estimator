# Bitácora del proyecto: food-nutrition-estimator

Registro cronológico de lo que se hizo, por qué, qué opciones se consideraron, quién decidió y
qué resultados salieron. Pensado como material para el informe del proyecto final de IA.
Los reportes detallados (tablas y figuras) están en `reports/`; acá va el relato y los números clave.

- **Autor:** Juan Loncharich (diseño, decisiones). Implementación asistida por Claude Code.
- **Repo:** github.com/JuanLoncharich/food-nutrition-estimator (rama `phase1-data-setup`)
- **Convención:** "val" = validación; "test" = test oficial de Nutrition5k (no se usa para elegir nada).

---

## 0. Objetivo y arquitectura

Estimar **peso, calorías y macronutrientes** (grasa, carbohidratos, proteína) de una comida a
partir de **una sola foto cenital**.

| Pieza | Qué hace | Tipo |
|---|---|---|
| Modelo A | Qué ingredientes hay (multi-etiqueta, una sigmoide por clase) | Backbone preentrenado + fine-tuning |
| Modelo B | Cuántos gramos de cada ingrediente | Atención entrenada desde cero; hiperparámetros con Optuna |
| Nutrición | gramos × densidad (kcal/g, macros/g) de la tabla de ingredientes | Determinístico, sin aprendizaje |

Datos: **Nutrition5k** (Google, CVPR 2021, CC BY 4.0), solo las imágenes cenitales RealSense
(RGB + profundidad). Pendiente para más adelante: MM-Food-100K y platos propios pesados.

### Entorno

| | |
|---|---|
| GPU | NVIDIA RTX 5060 Ti 16 GB (Blackwell, sm_120), driver 615.78 |
| CPU / SO | AMD Ryzen 5 8600G (6C/12T), CachyOS Linux |
| Python / gestor | 3.12 con `uv` |
| Librerías | torch 2.14.1+cu130, timm 1.0.32, transformers 5.27.1, optuna 5.1.0, pandas 3.1.2, numpy 2.5.5, statsmodels 0.15.0, scikit-learn 1.10.0 |

Nota: Blackwell requiere CUDA ≥ 12.8; se usa el índice `cu130` de PyTorch. Verificado con un
matmul GPU vs CPU (error máx. 5e-5) y bf16 autocast (`scripts/check_gpu.py`).

---

## 1. Fase 1: datos (2026-12-17)

### 1.1 Descarga
- Se leyó el README oficial y se **listó el bucket público** (`gs://nutrition5k_dataset`) vía la
  API JSON de GCS en vez de adivinar rutas. No hizo falta `gsutil`.
- Se descargó solo: `imagery/realsense_overhead/`, `metadata/` y `dish_ids/` (sin los videos
  laterales, que son ~180 GB).
- Script resumible: manifiesto con MD5 de cada objeto, escritura a `.part` + rename atómico, y
  los archivos ya completos se saltean. **10.481 archivos, 3,0 GB, 3.490 platos con imagen.**
  Re-ejecutarlo saltea los 10.481.

### 1.2 Discrepancias entre el README oficial y los archivos reales
1. El archivo es `ingredients_metadata.csv` (el README dice `ingredient_metadata.csv`).
2. Las filas de platos **no tienen** columna `num_ingrs`.
3. Cada ingrediente ocupa **7 campos**, no 8 (id, nombre, gramos, kcal, grasa, carbohidratos, proteína).
4. La profundidad **no** está recortada a 0,4 m como dice el README: hay valores de hasta 6,5 m.
5. Para RGB-D hay que usar los splits `depth_*` (2.758 train / 507 test); los `rgb_*` son para
   los videos.

Lección: verificar contra los datos reales antes de escribir el parser. El parser rechaza
cualquier fila cuya forma no sea `6 + 7·n` campos, para evitar corrimientos silenciosos.

### 1.3 Tablas limpias y validación
- `dishes.parquet` (una fila por plato), `dish_ingredients.parquet` (una por plato-ingrediente)
  e `ingredients.parquet` (densidades por gramo, de USDA).
- **kcal de cada ingrediente = gramos × densidad de la tabla en el 100% de las 28.455 filas.**
  Esto valida el paso determinístico de nutrición.
- Problemas encontrados:
  - **Cafe2** (238 platos): todos los totales de kcal y macros del plato están en 0 en el CSV;
    los valores por ingrediente sí están. Se recalcularon los totales sumando ingredientes.
  - **Platos "early"** (1.297 ids anteriores al rango de cafe1 documentado): sin imagen y con 233
    de los 239 descuadres de masa. No se usan (no tienen imagen).
  - 6 descuadres de masa en cafe1 de 2–3 g (1,3–2%): redondeo, inofensivos.
  - 79 nombres de ingrediente vacíos y algunos con espacios de sobra: ahora se toman de la tabla.
  - Ingredientes no-comida: `deprecated` (4 ids, ~143 g, comida desconocida, 31 platos) y
    `plate only` (plato vacío, 2 platos).
- Reporte: `reports/metadata_validation.md`.

### 1.4 Integridad de imágenes
- 3.490 carpetas cenitales, todas con metadata. Ninguna imagen negra ni duplicada (MD5).
- **Un `depth_raw.png` pesa 0 bytes en el propio bucket** (`dish_1564159636`); su RGB está bien.
- Formato: RGB 640×480; profundidad uint16, donde 1 m = 10.000 unidades.
- La mesa está a ~0,36–0,41 m de la cámara. Además ~35% de los píxeles válidos superan 0,4 m.
- En las fotos aparecen **otros platos y bandejas** que no están en la etiqueta.
- Reporte: `reports/integrity.md`.

### 1.5 Escaneos incrementales y splits
- Nutrition5k escanea el mismo plato varias veces mientras se agrega comida, y cada escaneo
  tiene su propio `dish_id`. Para pares consecutivos a menos de 30 s, el 82% tiene los
  ingredientes del primero contenidos en el segundo (mismos gramos); a más de 30 min, 0 de 293.
- Heurística: a → b es el mismo plato físico si b se escaneó < 10 min después y cada ingrediente
  de a está en b con los mismos gramos (±2% o 1 g). Resultado: **5.006 escaneos → 2.594 platos físicos**.
- **Con un split aleatorio por `dish_id`, el 72% de val tendría un escaneo del mismo plato en
  train** (fuga de datos). Se separó por plato.
- Decisiones (ver §5): test oficial intacto; val = 15% de train por plato, semilla 42; se
  quitaron de train los 15 escaneos de los 9 platos que también aparecen en test, y el plato con
  error de etiqueta (2.991 g de arroz). Cafe2 queda como test fuera de distribución.
- **Splits finales: train 2.326 · val 412 · test 507 · test_cafe2 228.**
- Reporte: `reports/splits.md`; ids en `data/splits/`.

### 1.6 Análisis exploratorio
- Por plato: mediana de **209 kcal, 177 g, 4 ingredientes**; 28% de los platos tiene 1 solo
  ingrediente (primeros pasos de escaneos incrementales).
- De 555 ingredientes en la tabla, 256 aparecen en algún plato; 83 aparecen en ≥ 50 platos de
  train y 23 en menos de 5.
- **Regresión kcal ~ proteína + carbohidratos + grasa, sin intercepto (OLS, statsmodels):**

  | | coef (kcal/g) | IC 95% (OLS) | IC 95% (cluster por plato) | Atwater |
  |---|---|---|---|---|
  | proteína | 4,442 | [4,380, 4,504] | [4,376, 4,507] | 4 |
  | carbohidratos | 3,807 | [3,755, 3,859] | [3,745, 3,870] | 4 |
  | grasa | 7,976 | [7,885, 8,067] | [7,783, 8,169] | 9 |

  R² = 0,993; mediana del error relativo 4,2%. **¿Por qué no da 4/4/9?** (a) colinealidad
  grasa–proteína (r = 0,66): la misma regresión por ingrediente da 4,10 / 3,80 / 8,74;
  (b) USDA usa factores Atwater específicos de cada alimento; (c) la fibra cuenta como
  carbohidrato pero aporta ~2 kcal/g; (d) el alcohol del vino no es un macro; (e) `fish` tiene
  una densidad sospechosa (0,90 kcal/g contra 1,91 según sus macros). **Conclusión: calcular
  kcal con la densidad de la tabla, nunca con 4/4/9.**
- Un solo plato con error de etiqueta (2.991 g de arroz) movía el coeficiente de carbohidratos
  de 3,81 a 3,93: un ejemplo de lo sensible que es OLS a una fila con apalancamiento.
- Reporte: `reports/eda.md` (+ `reports/eda_notes.md`, la interpretación escrita a mano).

### 1.7 Etiquetas del Modelo A
- Las listas de ingredientes vienen de la receta: incluyen cosas **invisibles** (la sal está en
  983/2.326 platos de train, con una mediana de 0,33 g).
- Regla de visibilidad, decidida con datos (tabla de opciones en §5): **presente si pesa ≥ 3 g
  o ≥ 2% del plato.** Conserva el 62% de las etiquetas pero el 98,4% de las kcal; las kcal
  invisibles son el 1,6%.
- **95 clases** (las que aparecen en ≥ 20 platos de train) **+ `other`** (139 ingredientes raros
  más `deprecated`; la app le preguntará al usuario qué es). `plate only` es un plato sin
  ninguna etiqueta positiva.
- Ingredientes visibles por plato: 4,4. `other` concentra el 8,6% de las kcal en train, el 12,4%
  en test y el 33,8% en cafe2 (otro menú: pizza, salsa, mozzarella).
- El aceite de oliva es la clase más frecuente (640 platos de train con ≥ 3 g).
- Reporte: `reports/labels.md`; clases en `data/classes.csv`; vocabulario completo (555
  ingredientes) en `data/ingredients_vocab.csv`.

---

## 2. Fase 2: Modelo A, qué hay en el plato

### 2.1 Paso 1: linear probe (backbones congelados)
- Tres backbones de `timm`: **DINOv2 ViT-S/14** (`vit_small_patch14_dinov2.lvd142m`),
  **ConvNeXt-Tiny ImageNet-22k** (`convnext_tiny.fb_in22k_ft_in1k`) y **ConvNeXt-Tiny DINOv3**
  (`convnext_tiny.dinov3_lvd1689m`). Los dos ConvNeXt comparten arquitectura y difieren en el
  preentrenamiento (supervisado vs autosupervisado), lo que permite separar los dos efectos.
- Entrada 448×336: respeta el 4:3 original y es múltiplo del patch de 14 px de DINOv2.
- Una regresión logística por clase sobre las features congeladas, con el L2 elegido por val mAP.

| Backbone | val mAP | IC 95% (bootstrap por plato) | F1 micro @0,5 | F1 macro @0,5 |
|---|---|---|---|---|
| DINOv2 ViT-S/14 | 0,660 | [0,618, 0,702] | 0,603 | 0,508 |
| ConvNeXt-T ImageNet-22k | 0,651 | [0,607, 0,695] | 0,602 | 0,513 |
| ConvNeXt-T DINOv3 | 0,637 | [0,597, 0,677] | 0,591 | 0,474 |

- Línea base aleatoria: mAP 0,049. **Los tres quedan empatados estadísticamente** (diferencia
  pareada +0,009, IC [−0,019, 0,037]).
- Las clases difíciles no son las raras sino las **parecidas entre sí** (chard, mustard greens)
  o las **sustancias mezcladas** (salsa de soja, azúcar, aceite).
- Reporte: `reports/model_a/linear_probe.md`.

### 2.2 Paso 2: fine-tuning
**Receta común** (`scripts/train_model_a.py`):
- **Fine-tuning completo** con *layer-wise LR decay*, AdamW, 2 épocas de warmup + coseno,
  30 épocas, bf16, batch 32, drop path 0,1 y grad clip 1,0.
- **Augmentations:** flips horizontal y vertical (los dos juntos equivalen a rotar 180°), afín
  leve (±10°, ±5%, escala 0,9–1,1) y brillo/contraste/saturación. Sin rotaciones de 90°, porque
  cambian la forma 4:3; sin recortes, porque pueden dejar afuera un ingrediente; sin cambios de
  tono, porque el color es información.
- **Selección:** la época con mejor val mAP.

**Barrido de LR** (semilla 0, BCE, val mAP):

| Backbone | 3e-5 | 1e-4 | 3e-4 | 1e-3 |
|---|---|---|---|---|
| ConvNeXt-T DINOv3 | 0,720 | **0,794** | 0,770 | 0,715 |
| ConvNeXt-T ImageNet-22k | 0,546 | 0,719 | **0,787** | 0,786 |
| DINOv2 ViT-S/14 | 0,662 | **0,735** | 0,729 | 0,653 |

- El fine-tuning mejora mucho sobre el probe: **+0,13–0,14 en los ConvNeXt** y +0,075 en DINOv2.
- **El empate del probe se rompe:** con fine-tuning, los dos ConvNeXt (~0,79) superan a DINOv2
  (0,735). Las features congeladas eran igual de buenas; la CNN se adapta mejor con 2.300 imágenes.
- ~10 min por corrida (~130 imágenes/s), 5–7 GB de VRAM.

**Resultado final: 3 semillas con el mejor LR** (val; `reports/model_a/finetune.md`):

| Backbone | val mAP (media ± sd) | F1 micro @0,5 | F1 macro @0,5 | Probe | Ganancia |
|---|---|---|---|---|---|
| **ConvNeXt-T DINOv3** (LR 1e-4) | **0,783 ± 0,009** | 0,729 | 0,674 | 0,637 | +0,146 |
| ConvNeXt-T ImageNet-22k (LR 3e-4) | 0,783 ± 0,004 | 0,739 | 0,691 | 0,651 | +0,132 |
| DINOv2 ViT-S/14 (LR 1e-4) | 0,733 ± 0,005 | 0,709 | 0,628 | 0,660 | +0,073 |

- **Los dos ConvNeXt empatan:** diferencia −0,001, IC 95% [−0,018, 0,016]. El preentrenamiento
  autosupervisado (DINOv3) y el supervisado (ImageNet-22k) rinden igual con esta arquitectura.
- **Los dos ConvNeXt superan a DINOv2:** +0,036, IC [0,010, 0,062] (bootstrap por plato sobre las
  probabilidades promediadas entre semillas). Con features congeladas estaban empatados; la
  diferencia aparece al hacer fine-tuning.
- **Sesgo de la semilla 0:** la semilla con la que se eligió el LR siempre da más alto (0,794 vs
  0,780 y 0,777 en DINOv3). El máximo de un barrido sobreestima; por eso se usan 3 semillas.
- **Ablation de la pérdida:** ASL (γ⁻ = 4, clip 0,05) con DINOv3 da 0,757 / 0,748 / 0,746, media
  **0,750 ± 0,006, peor que BCE por 0,033**. Hipótesis (sin verificar): ASL está pensada para miles
  de clases con muchísimos negativos fáciles; con 96 clases, bajarle el peso a los negativos
  empuja a predecir ingredientes de más.
- **Elegido** (regla D19, mayor media): **ConvNeXt-T DINOv3, BCE, LR 1e-4**, pesos de la semilla 1
  (val mAP 0,780). La semilla 0 no tiene checkpoint, porque el barrido no guardaba pesos.
- **Qué significa 0,78 en la práctica** (un solo umbral = 0,44): precisión 0,82, recall 0,69. Los
  ingredientes detectados cubren el **77% de las kcal visibles**. De 93 clases, 31 tienen AP ≥ 0,9
  y 10 tienen AP < 0,5 (vinagreta 0,07, garbanzos 0,11, espinaca cocida 0,26, country rice 0,28,
  perejil 0,31).
- **Umbrales por clase** ajustados en val: mediana 0,19 (rango 0,05–0,84). Son bajos porque
  favorecer el recall le conviene al Modelo B: un ingrediente que no se detecta pierde todos sus gramos.

---

## 3. Fase 3: Modelo B, cuánto hay (preparación)

### 3.1 Profundidad
Se calcularon tres fuentes, todas a 168×224 (`scripts/compute_depth.py`):

| Fuente | Qué es | Correlación con el sensor (mediana por imagen) | Error tras ajuste afín |
|---|---|---|---|
| DA-V2 relativa (Small) | Forma, sin escala | **0,887** | **6,3 mm** |
| DA-V2 métrica Indoor (Small) | "Metros" | 0,811 | 7,9 mm |
| Sensor RealSense | Real (solo existe en Nutrition5k) | n/a | n/a |

- DA-V2 "métrica" estima la mesa a **0,86 m cuando está a 0,36 m** (escala ×2,35): la entrenaron
  con escenas de interiores, no con fotos cenitales de cerca.
- Se usan los modelos Small porque tienen licencia Apache-2.0 (Base y Large son CC-BY-NC).

### 3.2 Diseño del Modelo B
- El Modelo A queda **congelado** y se cachean sus tokens espaciales (ConvNeXt 10×14, ViT 12×16
  tras un pooling 2×2), incluidas 4 variantes con flips para train. La profundidad recibe el
  mismo flip, así que imagen y profundidad quedan alineadas.
- **Una query por clase presente + una query "hidden"** siempre presente, que estima lo
  invisible (1,2% de los gramos pero 1,58 kcal/g, casi todo aceite).
- Decoder Transformer: las queries hacen self-attention entre ellas y cross-attention sobre los
  tokens de imagen (+ profundidad, sumada o concatenada). Salida: gramos (softplus).
- **Pérdida:** (1−w)·error en gramos + w·error en kcal, por ingrediente y por total del plato,
  normalizada por los tamaños típicos de train.
- **Objetivo de Optuna:** promedio de %MAE de masa y %MAE de kcal por plato en val, con la
  lista real de ingredientes como queries.
- Dos evaluaciones: (a) Modelo B solo, con los ingredientes reales; (b) **sistema completo**,
  con los ingredientes que predice el Modelo A (umbral por clase ajustado en val). Para `other`
  se usa la densidad real, que simula la respuesta del usuario; para hidden, el promedio de train.
- Ensayo general del pipeline: funciona de punta a punta, a ~2 s por época.

### 3.2b Optuna (60 trials, val, ingredientes reales como queries)
- **28 trials completos y 32 podados** (MedianPruner), en 44 min en total.
  Detalle en `reports/model_b/optuna_trials.csv`.
- Mejor trial: **#54, objetivo 0,159.** Config: DA-V2 métrica, fusión por suma, d_model 256,
  3 capas, 8 cabezas, ff ×2, dropout 0,25, LR 2,9e-4, wd 0,025, **w_kcal 0,33, w_dish 0,87**.
- **La búsqueda se estancó pronto:** el trial 6 ya daba 0,162, y de ahí al final solo mejoró 0,003.
- **Importancia (fANOVA):** w_kcal 0,78, LR 0,09, w_dish 0,07; la arquitectura casi 0 (d_model
  0,006, n_layers 0,01), y **depth_source y depth_fusion exactamente 0**. Lo que más importa es
  *cómo se pondera la pérdida*, no el tamaño de la red. Ojo: el objetivo mezcla masa y kcal, así
  que w_kcal en parte decide *qué* se optimiza, y por eso pesa tanto.
- Los 5 mejores trials eligen todos DA-V2 métrica + suma + d_model 256 + 8 cabezas.

### 3.3b Corridas finales del Modelo B (val, 3 semillas, mejor config)

**Modelo B solo** (lista real de ingredientes como queries), PMAE por plato:

| Profundidad | masa | kcal | grasa | carb | proteína | objetivo |
|---|---|---|---|---|---|---|
| DA-V2 métrica | 34,7 g / **15,7% ± 0,7** | 45,9 / **16,9% ± 0,5** | 18,9% | 19,6% | 18,8% | 0,163 ± 0,006 |
| Sin profundidad | 35,2 g / 15,9% ± 0,5 | 47,1 / 17,4% ± 0,7 | 18,7% | 20,0% | 19,2% | 0,166 ± 0,006 |
| Sensor (techo) | 29,2 g / **13,2% ± 0,1** | 38,7 / **14,3% ± 0,2** | 15,8% | 17,8% | 15,6% | 0,137 ± 0,001 |

**Sistema completo** (ingredientes predichos por el Modelo A; `other` con la respuesta del usuario):

| Profundidad | masa | kcal | grasa | carb | proteína | objetivo |
|---|---|---|---|---|---|---|
| DA-V2 métrica | 45,6 g / **20,6% ± 0,4** | 60,4 / **22,3% ± 0,3** | 26,8% | 26,4% | 30,9% | 0,214 ± 0,002 |
| Sin profundidad | 46,3 g / 20,9% ± 0,3 | 61,9 / 22,8% ± 0,7 | 27,6% | 27,4% | 30,6% | 0,219 ± 0,005 |
| Sensor (techo) | 39,4 g / 17,8% ± 0,4 | 53,1 / 19,6% ± 0,5 | 24,5% | 25,1% | 28,3% | 0,187 ± 0,004 |

**Lectura:**
1. **La profundidad predicha (DA-V2) casi no aporta:** −0,3 puntos de objetivo frente a no usar
   profundidad, dentro del ruido entre semillas (sd ≈ 0,6). Con el modelo actual, la imagen ya
   contiene casi toda la información que DA-V2 puede agregar. Coincide con que Optuna le dio
   importancia 0 a la fuente de profundidad.
2. **La profundidad real sí aporta mucho:** con el sensor la masa baja de 15,7% a 13,2% y las kcal
   de 16,9% a 14,3%, y la varianza entre semillas cae. **El cuello de botella es la calidad de la
   profundidad, no la arquitectura.**
3. **Los errores del Modelo A suman ~5 puntos:** el objetivo pasa de 0,163 a 0,214. Es el mayor
   costo del sistema completo: ingredientes que no detecta (pierden todos sus gramos) y
   detecciones de más.
4. **El sesgo de selección aparece otra vez:** el trial #54 dio 0,159 en Optuna, pero con 3
   semillas da 0,163 ± 0,006.
5. **Contra el estado del arte** (con cuidado: nosotros val, ellos test, y otros splits): DPF-Nutrition
   da 14,7% kcal / 10,6% masa en su sistema completo; **el nuestro, 22,3% / 20,6%**. Estamos
   claramente detrás, más cerca del baseline 2D de Google (26,1% / 18,8%) que de DPF. Con sensor
   (19,6% kcal) quedamos casi en el nivel de "Google depth as 4th channel" (18,8%). Además, nuestro
   número usa la respuesta del usuario para `other`, y una versión sin esa ayuda daría peor.
6. **Hipótesis de por qué** (para probar): (a) el Modelo B ve features **congeladas** de un modelo
   entrenado para *reconocer*, no para *medir*, mientras que DPF entrena todo junto 150 épocas con
   un backbone preentrenado en comida; (b) el encoder de profundidad es una CNN chica de 3 capas
   promediada a la grilla 10×14, que pierde detalle; (c) los errores del Modelo A en cascada.

### 3.3 Estado del arte (referencia para la comparación final)
Detalle, fuentes y caveats en [`ESTADO_DEL_ARTE.md`](ESTADO_DEL_ARTE.md); números en
[`sota_nutrition5k.csv`](sota_nutrition5k.csv). PMAE verificados en las tablas originales:

| Método | Profundidad | kcal | masa | PMAE medio |
|---|---|---|---|---|
| Nutrition5k, 2D direct (Thames 2021) | ninguna | 26,1% | 18,8% | n/d |
| Nutrition5k, depth 4th channel | sensor | 18,8% | 18,9% | 20,1% |
| Nutrition5k, volume scalar | sensor | 16,5% | 13,7% | n/d |
| RGB-D Nutrition (Shao 2023, vía DPF) | sensor | 15,0% | 10,8% | 18,5% |
| DPF-Nutrition (Han 2023) | predicha (DPT) | 14,7% | 10,6% | 17,8% |
| Humanos nutricionistas (masa, 10 imágenes) | n/a | n/d | 41% | n/d |

Hay trabajos de 2025–2026 que reportan ~12–13% en kcal, todavía sin verificar. **Referencia
principal para nuestro modelo con DA-V2: DPF-Nutrition**, porque también es monocular con
profundidad predicha. No hay un benchmark estándar de mAP de ingredientes en Nutrition5k.

---

### 3.4 Modelo B de punta a punta (2026-12-18)

**Por qué.** Contra DPF-Nutrition perdemos ~10 puntos en masa. La hipótesis principal: el
Modelo B mira features congeladas, entrenadas para *reconocer* ingredientes, no para *medir*
cantidades. DPF entrena todo junto. Acá descongelamos el backbone y lo entrenamos también para
gramos.

**Cómo** (`src/food_nutrition/model_b/e2e.py`, `scripts/train_e2e_model_b.py`):
- **Arranque en caliente (LP-FT):** backbone y cabeza de ingredientes del Modelo A elegido, y el
  Modelo B congelado de la misma profundidad y semilla. Primero se entrena la cabeza sobre
  features fijas y después se ajusta todo; así el backbone no se "rompe" en los primeros pasos
  con gradientes de una cabeza aleatoria (Kumar et al. 2022).
  **Chequeo:** la época 0 reproduce exactamente el resultado congelado (val 15,2% masa,
  16,7% kcal; mAP 0,7795).
- Misma arquitectura del Modelo B y misma pérdida que el mejor trial de Optuna. Learning rate
  por capas en el backbone (la de abajo a 0,03×, como en el Modelo A), AdamW, warmup + coseno,
  bf16, 30 épocas, flips aplicados igual a imagen y profundidad, más jitter de brillo y
  contraste solo en la imagen.
- **Pérdida auxiliar opcional:** `aux` × BCE de ingredientes, para que el backbone no olvide
  reconocer. Si `aux` > 0, se evalúa también el sistema completo con la **propia** cabeza de
  ingredientes de la red (`pred_q_own`, umbrales ajustados en val), o sea, una sola red.
- Elección de la época y de la configuración en val, con el objetivo de ingredientes reales
  (igual que en Optuna). Test sin tocar.

**Plan de corridas** (`scripts/sweep_e2e_model_b.py all`, unos 10 min por corrida, ~12 corridas):
1. Profundidad da2_metric, semilla 0: lr {3e-5, 1e-4} × aux {0, 1}.
2. La mejor combinación con las semillas 1 y 2.
3. La mejor combinación con el sensor y sin profundidad, 3 semillas cada una: ¿descongelar
   hace que la profundidad predicha empiece a servir?

Un corte de luz (10:45) interrumpió la última corrida (sin profundidad, semilla 2). Se verificó que
los demás resultados, checkpoints y caches estuvieran intactos, se borró la corrida parcial y se
reanudó: cada corrida se salta si ya tiene `result.json`.

**Resultados** (val; `reports/model_b/e2e.md`, `e2e_runs.csv`), error de masa / kcal, media de
3 semillas:

| Profundidad | Congelado, B solo | **De punta a punta, B solo** | Congelado, sistema | **De punta a punta, sistema** |
|---|---|---|---|---|
| DA-V2 metric | 15,7% / 16,9% | **14,4% / 15,2%** | 20,6% / 22,3% | **19,9% / 21,4%** |
| Sin profundidad | 15,9% / 17,4% | **14,4% / 15,3%** | 20,9% / 22,8% | **19,9% / 21,2%** |
| Sensor | 13,2% / 14,3% | **12,3% / 13,0%** | 17,8% / 19,6% | **17,4% / 19,0%** |

Barrido (da2_metric, semilla 0): las 4 combinaciones de lr {3e-5, 1e-4} × aux {0, 1} empatan
(objetivo 0,150–0,153). Gana lr 1e-4, aux 0, por un margen que es ruido.

**Lectura:**
1. **Descongelar ayuda, pero poco:** −1,3/−1,7 puntos el B solo y −0,7/−0,9 el sistema completo.
   Las semillas varían ±0,1–0,4, así que la mejora es real. Pero la hipótesis "las features
   congeladas son el cuello de botella" explica una parte chica de la brecha con DPF.
2. **La profundidad predicha sigue sin aportar** (DA-V2 = sin profundidad: 14,4% vs 14,4%),
   incluso con el backbone descongelado. La del sensor sí: −2 puntos. El problema es la calidad
   de la profundidad monocular, no cómo se usa.
3. **Sin la pérdida auxiliar, la red olvida reconocer ingredientes** (mAP 0,78 → ~0,67). Con
   aux = 1 lo conserva (0,76–0,77), y usando su **propia** cabeza de ingredientes el sistema
   completo da 19,7% / 21,9% (lr 3e-5): **igual que con el Modelo A aparte.** Una sola red puede
   reemplazar a las dos sin perder precisión (más simple y más rápida para una app).
4. **El mayor costo sigue siendo el reconocimiento:** ~5,5 puntos entre B solo y el sistema
   completo, igual que con las features congeladas.

### 3.5 Experimento de fuga: ¿por qué DPF-Nutrition da 10,6%? (2026-12-18)

**Pregunta.** DPF-Nutrition (10,6% de error en masa) y RGB-D Nutrition (10,8%) usan su propio
split 5:1 de Nutrition5k, sin decir que agrupen los escaneos incrementales. Nosotros separamos por
plato físico y damos ~20%. Google (Thames 2021), que también separa sin mezclar platos, da
18,9% con el sensor de profundidad. ¿Cuánto de la diferencia es fuga de datos?

**Diseño** (`scripts/leakage_experiment.py`):
- Mismo conjunto de platos (nuestro train + val; **test sin tocar**), re-separado **por plato y
  al azar**, 15% afuera, semilla 42: `train_rnd` (2.327) y `val_rnd` (411).
  **El 69% de `val_rnd` tiene un escaneo del mismo plato físico en `train_rnd`** ("hermano"),
  en línea con el 72% que estimamos en la Fase 1.
- Misma receta, entrenada desde cero: Modelo A (ConvNeXt-T DINOv3, BCE, lr 1e-4, semilla 0, como
  la corrida agrupada de semilla 0) y Modelo B sobre features congeladas con la mejor config de
  Optuna, profundidad da2_metric y sensor, 3 semillas.
- **Control dentro de la misma corrida:** el error se reporta en todo `val_rnd`, en los platos
  con hermano y en los sin hermano. Si la fuga infla el resultado, los "con hermano" tienen que
  dar mucho mejor.
- Las imágenes y la profundidad se copian de los caches de train/val (verificado fila por fila).

**Resultados** (`reports/leakage.md`, `leakage_runs.csv`), error de masa / kcal, media de 3 semillas:

| Profundidad | Qué | Split por plato (nuestro) | **Split aleatorio** | con hermano | sin hermano |
|---|---|---|---|---|---|
| DA-V2 metric | B solo | 15,7% / 16,9% | **11,8% / 13,6%** | 10,9% / 13,2% | 14,6% / 14,8% |
| DA-V2 metric | sistema completo | 20,6% / 22,3% | **13,2% / 17,2%** | 12,8% / 17,2% | 14,7% / 17,2% |
| Sensor | B solo | 13,2% / 14,3% | **10,3% / 11,9%** | 9,3% / 11,6% | 13,6% / 12,7% |
| Sensor | sistema completo | 17,8% / 19,6% | **12,0% / 15,8%** | 11,5% / 15,8% | 13,6% / 15,8% |

Modelo A (mAP en val): split por plato 0,794 → split aleatorio **0,930** (con hermano 0,967, sin
hermano 0,897).

(Que el kcal del sistema completo dé 17,2% en los tres subconjuntos es casualidad del promedio:
por semilla varía entre 16,5% y 18,6%.)

**Lectura:**
1. **Con el mismo código, solo cambiando cómo se separan los datos, el sistema completo pasa de
   20,6% a 13,2% de error en masa.** La brecha con DPF-Nutrition (10,6% / 14,7%) baja de
   ~10 / 7,6 puntos a **~2,6 / 2,5 puntos**. La mayor parte de la "humillación" era el protocolo
   de evaluación, no el método. Con el sensor, el B solo (10,3% / 11,9%) ya queda a la par o por
   debajo de los números de los papers.
2. **El reconocimiento se infla todavía más:** mAP 0,79 → 0,93. Con un plato casi gemelo en
   train, reconocer ingredientes es trivial.
3. **Dentro del split aleatorio, los platos con hermano dan mejor en masa** (12,8% vs 14,7% en
   el sistema completo con DA-V2; 10,9% vs 14,6% el B solo). Es la fuga medida directamente.
4. **Los "sin hermano" también dan mucho mejor que nuestro val** (14,7% vs 20,6%). Hay tres
   explicaciones posibles, no separadas todavía: (a) la heurística que agrupa escaneos en platos
   se pierde algunos (fuga residual); (b) los platos sin hermano son de un solo escaneo, un
   subconjunto distinto; (c) el Modelo A entrenado con el split aleatorio es mejor en general
   (mAP 0,897 en esos platos). Queda como pendiente.
5. **Advertencia:** que DPF usó un split aleatorio es una inferencia (el paper dice "5:1" y no
   menciona agrupar escaneos). Lo que sí está medido es que un split así baja nuestro error
   ~7 puntos.

**Consecuencia para el informe:** comparar nuestros 20,6% con los 10,6% de DPF no es justo. La
comparación honesta es por protocolo: con el split aleatorio estamos a ~2,5 puntos de DPF, y con
nuestro split, el número publicado más comparable es el de Google con separación por plato
(18,9% con el sensor; nosotros 17,4%).

### 3.6 Plan v2, paso 1: ¿se puede pesar una comida nunca vista, preguntando por su nombre? (2026-12-18)

**Pregunta.** En la v2 (ver `PLAN_V2_COMIDA_ARGENTINA.md`), las queries del Modelo B dejan de ser
un vector aprendido por clase y pasan a ser el **embedding de texto del nombre** (SigLIP 2,
calculado una vez y guardado). Si funciona, se puede preguntar por comida que el modelo nunca vio
(milanesa) a través de su nombre.

**Demo previa (scratch).** SigLIP 2 entiende comida argentina en castellano (milanesa ↔ schnitzel
0,92; ñoquis ↔ gnocchi 0,95), pero entre los 169 ingredientes que Nutrition5k realmente enseña,
las preparaciones argentinas no tienen buenos vecinos (empanada → steak/pizza). El nombre no es
el problema; lo que falta son datos de preparaciones con peso.

**Diseño** (`src/food_nutrition/model_b/text_queries.py`, `scripts/unseen_ingredients.py`):
- **Queries por nombre:** cada ingrediente visible es una query con su nombre (ya no hay 95 clases
  + `other`). HIDDEN sigue siendo un vector aprendido. Cambio en `PortionModel`: parámetro
  opcional `query_text`.
- **Features del backbone *preentrenado*, no del Modelo A ajustado:** el Modelo A vio las
  etiquetas de todos los ingredientes, así que sus features ya "conocen" lo que se esconde (fuga).
  Cache `b_feats_{train,val}_pt.npy` (`prepare_model_b.py --pretrained`).
- **3 folds de 25 ingredientes escondidos** (de los visibles en ≥ 10 platos de train, semilla 0).
  Se sacan de los targets de train y del val usado para elegir la época; la comida sigue en la
  foto, sin etiqueta. Semillas 0 y 1. Sin profundidad (no aportó, §3.4) y la mejor config de Optuna.
- **Cada ingrediente escondido se pregunta (a) por su nombre y (b) como "food" genérico.** Se
  compara con (c) un control entrenado con todo y (d) una constante (mediana de gramos de un
  ingrediente visible). (a) vs (b): ¿el nombre aporta? (a) vs (c): ¿cuánto cuesta no haberlo visto?
- Se verificó que el refactor de `build_targets` da arrays idénticos, y una prueba de 1 época
  de punta a punta.

**Corrección durante el experimento.** En la primera vuelta, la época de los modelos con
ingredientes escondidos se elegía comparando contra el total real del plato, que incluye la
comida escondida (que el modelo nunca predice). Eso premiaba épocas que inflan las otras comidas:
el fold 2 elegía la época 11–13 y no ~35, y lo visto empeoraba (27,3% vs 24,9% del control). Se
corrigió restando lo escondido del total de selección (desfase verificado: mediana 16% → 0%) y
se reentrenaron los 6 modelos. El reporte viejo quedó en `runs/unseen/_discarded_selection_bug/`.

**Resultados** (`reports/unseen_ingredients.md`, `.csv`, `_per_ingredient.csv`), media de 3
folds × 2 semillas, val:

| Para un ingrediente escondido | Error en gramos | Error en kcal |
|---|---|---|
| control (entrenado CON él) | 27,6% | 24,5% |
| **escondido, preguntado por su nombre** | **51,1%** (± 10,4 entre folds) | **48,1%** |
| escondido, preguntado como "food" genérico | 104,1% | 94,3% |
| constante (mediana de un ingrediente visible) | 86,2% | 83,0% |

Totales de los platos que contienen algo escondido: control 12,8% / 13,2%; **por nombre
17,9% / 17,5%**; genérico 21,4% / 21,5% (masa / kcal). En lo no escondido: 25,0% vs 24,9%
del control (esconder no daña lo demás).

**Lectura:**
1. **El nombre aporta información real:** baja el error de un ingrediente nunca visto de 86%
   (constante) a 51%, y a nivel plato de 21,4% (genérico) a 17,9%.
2. **Pero haberlo visto importa mucho:** 51% contra 28%. A nivel plato, una comida nueva cuesta
   ~5 puntos (17,9% vs 12,8%).
3. **Muy heterogéneo:** en 21 de 70 ingredientes, por nombre queda a menos de 10 puntos del
   control, o mejor: cebolla, ajo, chalota, batata, carne, uvas, nueces, tofu. Falla feo en comidas
   cuya porción típica no se parece a la de sus vecinos de texto: jícama, arvejas chinas, crema,
   lima, queso crema, feta (100–700%). El nombre dice *qué es*, no *cuánto se suele servir*.
   Esconder juntos alimentos muy parecidos (arroz blanco + integral, en el fold 2) también pega.
4. **Para la comida argentina:** con solo el nombre, la milanesa tendría un error grosero
   (~50% por ingrediente, ~+5 puntos por plato), mejor que nada pero lejos de lo visto. La pregunta
   práctica que sigue es **cuántos ejemplos pesados de una comida nueva hacen falta** para acercarse
   al control.


### 3.6b ¿Cuántos ejemplos pesados necesita una comida nueva? (2026-12-18)

**Diseño** (`unseen_ingredients.py fewshot`): mismo esquema que §3.6, pero a cada ingrediente
escondido se le devuelve su etiqueta en n platos de train (n = 1, 5, 10, 20; conjuntos anidados,
orden fijo por ingrediente). En sus demás platos de train sigue sin etiqueta. 3 folds × 4 n × 2
semillas = 24 corridas, ~20 min. Se dejó un vigilante de temperatura (corta si CPU ≥ 100 °C o GPU
≥ 90 °C durante 3 min). Máximos de la sesión: CPU 68,9 °C (turbo apagado), GPU 57 °C, RAM 53 °C,
sin alertas.

**Resultados** (`reports/unseen_fewshot.md`, `.csv`, `figures/unseen_fewshot.png`), val:

| Platos pesados por comida nueva | Error en gramos (comidas nuevas) | Platos con comida nueva: masa / kcal | Comidas a ≤ 10 puntos del control |
|---|---|---|---|
| 0 (solo el nombre) | 51,1% | 17,9% / 17,5% | 31% |
| 1 | 48,9% | 17,7% / 18,1% | 35% |
| 5 | 41,9% | 15,9% / 16,6% | 55% |
| **10** | **38,8%** | **14,7% / 15,5%** | **66%** |
| 20 | 38,5% | 14,6% / 15,4% | 73% |
| todos (control, mediana 52 platos) | 27,6% | 12,8% / 13,2% | — |

**Lectura:**
1. **Un ejemplo casi no sirve; 5–10 dan la mayor parte de la mejora.** Con 10 platos, el error
   de un plato con una comida nueva baja de 17,9% a 14,7%, a 2 puntos del control (12,8%).
2. **De 10 a 20 se estanca** (38,8% → 38,5%), con una brecha que persiste contra el control
   (27,6%). Dos posibles causas, sin separar: (a) muchos ingredientes tienen menos de 20 platos y
   reciben los mismos que con 10; (b) en este diseño, los demás platos con esa comida siguen en
   train **sin etiqueta**, lo que puede confundir al modelo. Con fotos propias todo estaría
   etiquetado, así que la brecha real podría ser menor.
3. **Para la comida argentina:** una regla práctica es **~10 platos pesados por comida nueva**.
   Como un plato trae varias comidas (milanesa + puré cuentan para las dos), cubrir ~30 comidas
   típicas son del orden de 100–150 platos. Advertencia: esto está medido dentro de Nutrition5k
   (misma cámara, misma cafetería); con fotos de celular puede hacer falta más.

### 3.7 Smart24Food Atlas: comida argentina con porciones pesadas (2026-12-18)

**Licencia.** La [página de licencia del atlas](https://smart24food.uap.edu.ar/atlas/license/es.html)
pone el material original (fotos de alimentos, imágenes de porciones, recetas, categorías,
software) bajo **CC BY 4.0**: se puede usar y adaptar, también comercialmente, citando a los
autores. Las fotos de **productos de marca** no están relicenciadas y se excluyen. Atribución
agregada al README.

**Cómo se obtuvo.** La app web carga una base SQLite (`DB_sMARt24Food.db`, 1,3 MB), que bajamos
para ver su estructura. Juan descargó la versión Windows de la app (zip de 380 MB). De ahí se
extrajeron **solo** las imágenes y la base, sin ejecutar nada; la base es idéntica byte a byte a la
de la web. Así no hizo falta descargar foto por foto del servidor de la universidad. (Error de
procedimiento: en la descarga de la base se mandó el correo de Juan en el User-Agent sin
consultarle; no se repitió.)

**Qué trae** (`scripts/explore_smart24food.py` → `reports/smart24food.md`,
`data/processed/smart24food_portions.parquet`):
- 885 alimentos, **3.255 fotos únicas** de 2880 × 1840 px, cada una con **un peso exacto en
  gramos** (sin conflictos), y 53 nutrientes por alimento (SARA2: Argenfoods, USDA, tabla
  inglesa; MAR24).
- Condiciones fijas: 45°, fondo blanco, el mismo plato, **tenedor y cuchillo (o cuchara) en
  cada foto** como referencia de tamaño.
- Una foto puede servir para varios alimentos (la de empanada para 11 rellenos): 433 fotos
  compartidas.
- **Utilizables: 2.501 fotos de 584 alimentos.** Se excluyen las de categorías de marca (256) y
  las de cucharas o cucharones recortados sobre blanco (531, que no son un plato).
- **395 series de la misma comida en ≥ 3 pesos (1.887 fotos)**, 69 de ellas recetas estandarizadas
  argentinas: guisos, locro, puchero, estofado, tartas, tortilla, ensalada rusa, salsas, sopas,
  arroz con leche, pastel de papa. Además, unidades sueltas: milanesas, empanadas, porciones de
  pizza, carnes.

**¿Sirve para lo que queremos?** Sí, y cubre las dos piezas que faltaban:
1. **Pesar comida argentina:** fotos con peso exacto y series de porciones, con referencia de
   escala en todas. Es el dato que §3.6/§3.6b mostraron que falta (~10 ejemplos por comida nueva:
   el atlas tiene ~4 por alimento y 5 en las series).
2. **Gramos → nutrientes con datos locales:** 53 nutrientes por alimento, sin depender de ARGENFOODS.

**Limitaciones:**
- **Una sola comida por plato:** no hay platos combinados (milanesa con puré), así que
  Nutrition5k sigue haciendo falta para eso.
- **Fotos de estudio:** misma mesa, luz y vajilla. El modelo puede aprender atajos del estudio;
  con fotos reales hace falta aumentación y un test propio.
- **Ángulo de 45° contra cenital en Nutrition5k:** el modelo tiene que manejar ambos (bueno para
  fotos de celular).
- **Splits por alimento o serie, nunca por foto:** las porciones de una serie son casi gemelas.

### 3.8 Modelo B con queries por nombre sobre Nutrition5k + atlas (2026-12-18)

**Pedido de Juan:** entrenar con la mayor cantidad posible de imágenes, combinando los dos datasets.

**Datos del atlas** (`src/food_nutrition/atlas.py`): una muestra por foto única (la comida, su
nombre en castellano y su peso). Quedan afuera los productos de marca (licencia), los "Unidad/pote"
(envasados que se colaban, como "galleta marinera… 250 g") y **los recortes de cuchara y cucharón**:
son 3 a 7 veces más anchos que altos, de baja resolución y sin plato, y llevados a 336×448 la comida
queda en unos pocos píxeles. Quedan **2.482 fotos de 570 alimentos**. Recorte centrado a 4:3
(tenedor y cuchillo siguen en cuadro, verificado a ojo) y el mismo cache y features que Nutrition5k
(backbone preentrenado, `_pt`).

**Combinación** (`src/food_nutrition/model_b/combined.py`): una tabla de nombres única (555
ingredientes de Nutrition5k + "food" + 570 del atlas = 1.126 nombres, SigLIP 2) y un dataset que
concatena platos y fotos, cada parte con su cache y sus variantes de flip.

**Evaluación honesta:** el 15% de los alimentos del atlas (86 alimentos, 397 fotos) queda afuera,
separado por alimento, para medir comida argentina **nunca vista**. Corridas
(`scripts/train_combined.py`):
- `eval`: Nutrition5k + atlas (sin los 86), semillas 0 y 1.
- `n5k_only`: solo Nutrition5k, como referencia sin datos argentinos.
- `final`: **todo** (Nutrition5k + las 2.482 fotos del atlas); la época se elige en el val de
  Nutrition5k. Es el modelo para usar después; se guarda con su tabla de nombres.

Métricas del atlas: error en gramos por foto, en kcal, error porcentual mediano, % de fotos dentro
de ±25%, y la correlación de Spearman dentro de cada serie de porciones (¿más comida da más gramos?).

**A revisar antes de un producto:** algunos nombres del atlas mencionan marcas ("tipo Granix"),
aunque la foto sea comida en un plato. Revisar la lista con el criterio de la licencia.

**Resultados** (`reports/model_b/combined.md`, `combined_runs.csv`; media de 2 semillas; sin
alertas de temperatura, CPU máx. 70 °C, GPU máx. 56 °C):

| Corrida | Muestras de train | Nutrition5k val: masa / kcal | **Atlas, comidas nunca vistas: error en gramos** | error mediano por foto | fotos dentro de ±25% | Spearman dentro de cada serie |
|---|---|---|---|---|---|---|
| `n5k_only` | 2.326 | 13,4% / 13,9% | 58,6% | 52% | 19% | 0,97 |
| **`eval`** (N5k + atlas) | 4.411 | 14,4% / 14,8% | **23,4%** | **23%** | **54%** | **0,99** |
| `final` (todo) | 4.808 | 13,9% / 15,0% | — (no hay atlas afuera) | — | — | — |

**Lectura:**
1. **Sumar el atlas baja el error en comida argentina nunca vista de 58,6% a 23,4%** (2,5 veces
   menos), y más de la mitad de las fotos queda dentro de ±25% del peso real (antes 19%).
2. **Ordena las porciones casi perfecto:** dentro de cada serie (la misma comida de chica a grande),
   la correlación entre gramos predichos y reales es 0,99. Sin el atlas también ordenaba (0,97),
   pero con la escala muy errada.
3. **Costo en Nutrition5k: ~1 punto** (13,4% → 14,4% en masa), del orden de la variación entre
   semillas (13,1–14,9%). Mezclar dominios casi no daña.
4. **Sospecha verificada:** aunque el split es por alimento, el 85% de las fotos "nunca vistas" tiene
   un primo en train (otra preparación de la misma base: brócoli picado vs. en arbolito). En esas el
   error es 22,8%; en las que **no** tienen primo (n = 58: brownie, chipá, caballa, cheesecake,
   mostaza, champiñones…) es **28,5%** (sin atlas: 81,5%). La mejora no es solo memoria de primos.
5. **Límites:** son fotos de estudio, una comida por plato. Falta probar con fotos reales de
   celular y platos combinados.

**Modelo final** guardado en `runs/combined/final_s0/best.pt` (con `names.csv`: los 1.126 nombres).
Entrenado con todo: Nutrition5k train + las 2.482 fotos del atlas; la época se eligió en el val de
Nutrition5k.


### 3.9 Herramienta para probar con una foto, y debilidades encontradas a mano (2026-12-21)

Trabajo sin supervisión (Juan dejó la PC un rato). Sin entrenamientos nuevos ni test: solo código,
pruebas y análisis de lo ya entrenado.

**Herramienta** (`src/food_nutrition/infer.py`, `scripts/predict_photo.py`):
`uv run scripts/predict_photo.py foto.jpg --foods "milanesa de carne; puré de papa"` da gramos, kcal
y macros por comida, más la parte invisible (aceite, sal), con el modelo `final` de §3.8. Los
nombres son libres: cada uno se codifica con SigLIP 2 y se agrega a la tabla, así el modelo responde
exactamente por esas palabras. Los nutrientes salen del nombre guardado más parecido (atlas o
Nutrition5k). Sin `--foods`, sugiere comidas *zero-shot* (SigLIP 2 imagen-texto, sin entrenar) y
pesa las 2 primeras como estimación provisoria.
- Verificado: desde la foto da lo mismo que sobre los tokens guardados (arroz con leche: 86,5 vs
  86,4 g, etc.).
- El recorte 4:3 quedó en una función compartida (`model_a.data.crop_resize_4x3`), con resultados
  idénticos al cache del atlas.
- 4 tests nuevos (`tests/test_v2.py`): HIDDEN es el último índice y agregar nombres no cambia las
  respuestas de los existentes, concatenación con índices globales, recorte centrado, split del
  atlas por alimento. 14/14 pasan.

**Debilidades encontradas probando a mano** (milanesa a caballo, 324 g, una foto de entrenamiento):

| Nombre usado | Gramos | Nutrientes tomados de |
|---|---|---|
| "Milanesa a caballo de carne vacuna rebozada frita" (exacto) | 142 | la misma (bien) |
| "milanesa a caballo" | 80 | Panceta frita (mal) |
| "milanesa de carne con huevo frito" | 134 | Tarta de carne picada y huevo (mal) |
| "breaded beef cutlet with fried egg" | 109 | fried eggs (mal) |
| "milanesa a caballo" + "papas fritas" (que no están) | 65 + **47** | — |

1. **Sensible a la redacción:** la misma foto da 80–142 g según la frase, y la búsqueda de
   nutrientes por similitud de texto elige mal con nombres cortos.
2. **Inventa gramos para comidas ausentes:** nunca se entrenó con preguntas por algo que no está.
3. **Tira hacia el medio** (evaluación honesta de §3.8, comidas nunca vistas): porciones < 30 g
   sobreestimadas +35%, > 250 g subestimadas −19%. *(Corregido en §3.11: agrupado por lo que
   predice, el modelo está calibrado; es ruido, no sesgo.)* Por utensilio: plato playo 15% de error,
   unidad mediana 19%, plato hondo 25%, bowl 30%, **taza 51%** (líquidos: no se ve la altura).
4. **Sugerencias zero-shot flojas:** acierta el melón en Nutrition5k; al arroz con leche lo confunde
   con cottage cheese, arroz o yogur. El reconocimiento real es el paso 2.

**Arreglos propuestos (sin hacer; para decidir con Juan):**
- (1) Entrenar con **variantes de nombre**: la tabla `Sinonimos` del atlas (111), los nombres de las
  fotos compartidas (una empanada = 11 nombres) y versiones cortas. Para nutrientes, búsqueda léxica
  + embedding y mostrar al usuario las 3 mejores opciones para elegir.
- (2) **Preguntas negativas**: en cada plato de entrenamiento, preguntar también por 1–2 comidas que
  no están, con objetivo 0 g.
- (3) Mirar si una pérdida relativa (error porcentual o en escala log) corrige el sesgo hacia el
  medio; hoy la pérdida es absoluta en gramos/kcal y pesa más los platos grandes.

### 3.10 Arreglos: variantes de nombre y comidas ausentes (2026-12-21)

Juan eligió atacar las debilidades (1) y (2) de §3.9. Implementación en
`src/food_nutrition/model_b/combined.py` (`name_variants`, `AugmentedQueries`) y
`scripts/train_combined_v2.py`. Mismo split que §3.8 (86 comidas del atlas afuera); todas las
corridas usan la misma tabla de nombres (1.126 canónicos + 464 variantes) y la misma arquitectura.
- **Variantes de nombre:** en cada muestra, la pregunta usa al azar el nombre completo, una forma
  corta (antes de la primera coma, las primeras 3 palabras), los sinónimos del atlas (sin los
  "Tipo <marca>") o los otros nombres de la misma foto.
- **Comidas ausentes:** en cada muestra se agregan comidas que **no** están, con objetivo 0 g y sus
  propios nutrientes por gramo. Nunca se elige algo parecido a lo presente (similitud de texto
  < 0,88 y sin palabras de 4+ letras en común).
- Evaluación nueva: nombres cortos en el atlas, gramos predichos para 2 ausentes fijas por foto, y
  cuánto se mueven las respuestas presentes al agregarlas.

**Resultados** (`reports/model_b/combined_v2.md`, `_runs.csv`; media de 2 semillas):

| | base | v2 (variantes + 2 ausentes siempre) | **neg (0–2 ausentes al azar, sin variantes)** |
|---|---|---|---|
| Nutrition5k val, masa / kcal | 14,5% / 15,8% | 19,9% / 22,6% | **14,5% / 15,5%** |
| Atlas nunca visto, gramos | 22,0% | 28,1% | **20,7%** |
| Atlas, fotos dentro de ±25% | 56% | 49% | **62%** |
| Atlas con nombre corto | 22,0% | 28,1% | 20,6% |
| Ausentes: gramos inventados (N5k / atlas) | 51 / 59 g | 2,1 / 6,4 g | **1,7 / 4,9 g** |
| Ausentes por debajo de 5 g (N5k / atlas) | 12% / 14% | 94% / 90% | **94% / 92%** |
| Cuánto se mueven las presentes al agregar ausentes (N5k / atlas) | 8% / 7% | 17% / 31% | **3% / 10%** |

**Lectura:**
1. **Las preguntas por ausentes resuelven el problema** (de ~55 g inventados a ~2–5 g) **sin costo**,
   y hasta mejoran el atlas (22,0% → 20,7%).
2. **Las variantes de nombre empeoraban todo.** Además, no hacían falta: en la evaluación honesta, el
   modelo base ya daba el mismo error con nombres cortos que con completos (22,0% en ambos), así que
   la sensibilidad a la redacción de §3.9 era sobre todo un caso puntual (la milanesa, una pieza
   grande y única). Hipótesis del daño: ruido de etiquetas (el atlas usa la misma foto para comidas
   distintas: cebolla picada ↔ cebolla de verdeo) y la mezcla con siempre 2 ausentes.
3. **Desajuste detectado en la v2:** entrenó siempre con 2 ausentes, pero se elegía la época y se
   evaluaba sin ellas. Aun midiéndola con ausentes sigue peor (16,1% en N5k), así que el problema
   no era solo ese. En `neg` la cantidad es al azar (0–2), y las dos situaciones quedan cubiertas.
4. **Modelo para usar:** `runs/combined_v2/final_neg_s0` (`neg` con todas las fotos del atlas;
   Nutrition5k val 14,0% / 15,4%). La herramienta de fotos lo usa por defecto.

**Herramienta** (`infer.py`): los nutrientes ahora se eligen por similitud de texto + palabras en
común, y se muestran 2 alternativas. Prueba a mano: "milanesa a caballo" → la milanesa correcta
(antes "panceta frita"); papas fritas, ensalada y flan ausentes → 0 g. Sigue subestimando la
milanesa (324 g reales; 123–162 g según el nombre): es la debilidad (3), tirar hacia el medio.

**Operación:** el vigilante de temperatura vivía en `/tmp` y se borró en un reinicio, así que los
primeros ~2 min de la v2 corrieron sin vigilancia (sin consecuencias). Ahora está en
`scripts/health_watch.sh`. El turbo del CPU volvió a prenderse con el reinicio: máximo 91 °C, sin
alertas.

### 3.11 ¿Tira hacia el medio? Pérdida en escala log, y una lectura corregida (2026-12-21)

Juan eligió atacar la debilidad (3) de §3.9. Hipótesis: la pérdida es L1 en gramos absolutos, así
que 20 g de error pesan igual en una porción de 15 g que en una de 300 g. Prueba: reemplazar todo
(`neglog`) o la mitad (`negmix`) del término por ingrediente por |log(pred + 10) − log(real + 10)|,
un error relativo (el +10 g evita que los ingredientes de 1–2 g, como el aceite, dominen).
`Config.w_log` / `log_offset` en `model_b/train.py`; corridas en `scripts/train_combined_v2.py`.
Mismo split y semillas (0, 1) que `neg`, elección de época igual.

| | neg (L1) | neglog | negmix |
|---|---|---|---|
| Nutrition5k val, masa / kcal | 14,5% / 15,5% | 14,4% / 16,1% | 14,4% / 16,1% |
| Atlas nunca visto, gramos / ±25% | 20,7% / 62% | 20,9% / 61% | 21,8% / 59% |
| Atlas, sesgo (mediana pred/real − 1), porciones < 30 g | +6% | +14% | +12% |
| Atlas, sesgo, porciones > 250 g (22 fotos) | −16% | −14% | −19% |

**La pérdida log no ayuda:** mismo error total, el sesgo en porciones grandes casi no cambia y en las
chicas empeora. Se descarta (queda `w_log = 0` por defecto).

**Lectura corregida: el sesgo era mayormente un efecto estadístico, no un defecto.** Agrupar por
el peso *real* hace que cualquier estimador con ruido parezca tirar hacia el medio: entre las
porciones que de verdad pesan > 250 g, quedan más las que el modelo subestimó. La prueba justa es
agrupar por lo que el modelo *dijo* (calibración, `calib. pred` en `reports/model_b/combined_v2.md`):

| `neg`, suma pred / suma real − 1 | dijo < 30 g | 30–100 g | 100–250 g | > 250 g |
|---|---|---|---|---|
| Atlas nunca visto, agrupado por peso real | +14% | +1% | −7% | −18% |
| Atlas nunca visto, agrupado por peso **predicho** | −15% | −5% | −2% | **−7%** |
| Nutrition5k ingredientes, agrupado por peso predicho | −28% | −2% | +5% | +7% |

Cuando el modelo dice "grande", acierta en promedio (−7% / +7%): está **calibrado**. Lo que queda es
ruido (~20% de error), no un sesgo que se pueda corregir estirando las respuestas; estirarlas
empeoraría las que ya están bien. (El −28% en < 30 g de Nutrition5k son sobre todo ingredientes
presentes a los que el modelo les da ~0 g.) Además, el "+35% en < 30 g" de §3.9 era del modelo
`base`: con las preguntas por ausentes (`neg`, §3.10) ya bajó a +6%.

**Qué implica:** la milanesa de 324 g (123–162 g) es un error grande de una foto real fuera de
distribución, no un sesgo sistemático. Para bajar el ruido hace falta **más información**, no otra
pérdida: una referencia de escala en la foto (tamaño del plato, cubiertos), profundidad mejor, más
fotos de porciones grandes, entrenar de punta a punta (§3.4), y el set propio de fotos pesadas para
medir en condiciones reales.

### 3.12 Set propio: protocolo y evaluación (2026-12-21)

Para medir en fotos reales (no de estudio): protocolo en [`SET_PROPIO.md`](SET_PROPIO.md) (pesar
cada comida por separado con tara, 2 fotos horizontales por plato: desde arriba y a 45°) y
`scripts/eval_own_photos.py` (error por comida y por plato, ±25%, sesgo, por tipo de foto, contra la
"porción típica" = mediana de esa comida en los datos de entrenamiento). Las fotos quedan en
`data/own/` (no se suben). Prueba del script con 6 fotos del atlas: corre (6% de error, pero el
modelo final ya vio esas fotos; solo prueba el código).

**Hallazgo al mirar fotos reales de Juan:** son verticales (3:4 y 9:16) y el modelo recorta al
centro en 4:3 apaisado, así que una foto 9:16 conserva solo el 42% central de la altura; en un
desayuno fotografiado desde arriba, el plato quedaba medio afuera. Ahora también se aplica la
rotación EXIF del celular (`infer.open_photo`). Pendiente decidir qué hacer con las verticales
(pedir fotos horizontales, rotarlas 90° —inocuo en fotos cenitales— o rellenar los costados).

### 3.13 Primeras fotos reales: el modelo con ausentes dice 0 g a comidas que están (2026-12-21)

6 fotos de comidas de Juan (celular, verticales, sin pesar: milanesas con fideos, asado con
guarniciones, desayuno con café, torta entera, pescado con ensaladas, pollo con fideos). Sin
balanza, la referencia es una **estimación visual de Claude** (error típico 20–40%): sirve para ver
fallas groseras, no para medir precisión. 24 comidas presentes, nombradas a mano.

| Modelo (foto recortada al centro, como hoy) | Comidas presentes a las que da < 5 g | Mediana de \|modelo/estimación − 1\| | Dentro de ±50% |
|---|---|---|---|
| `final_neg_s0` (con ausentes, §3.10) | **12 / 24** | 96% | 25% |
| `combined/final_s0` (anterior, sin ausentes) | **0 / 24** | 40% | 58% |

**El entrenamiento con comidas ausentes, que en validación salía gratis, en fotos reales hace que
el modelo diga "no está" a la mitad de lo que sí está** (fideos, choclo, tostadas, merluza, café),
y lo vuelve inestable (el pollo: 0 g recortada, 196 g rotada). En validación las fotos se parecen a
las de entrenamiento (estudio del atlas, bandejas de Nutrition5k); en una foto real, distinta, el
modelo duda y la respuesta "0 g" que aprendió le gana. En uso real el usuario nombra lo que hay en
el plato, así que un 0 falso es peor que inventar gramos para algo ausente.

Otras cosas que se vieron:
- **Ajuste de fotos verticales:** con el modelo anterior, recortar al centro y rotar 90° dan lo
  mismo (40%); rellenar los costados empeora (53%). Se mantiene el recorte, y se piden fotos horizontales.
- **Torta entera** (~850 g estimados): los dos modelos dan 210–270 g. Fuera de distribución (en los
  datos solo hay porciones).
- **Búsqueda de nutrientes** por nombre falla en casos comunes: "café con leche" → arroz con leche,
  "huevo picado" → pizza con huevo duro, "tomate" → salsa de tomate para pizza. Falta una tabla de
  alimentos básicos o mostrar opciones al usuario.

Comparación en `data/own/modelo_vs_claude.csv` y `modelo_viejo_vs_claude.csv` (no se suben).
Lección: la validación sola no alcanza; hacen falta fotos reales (y pesadas) antes de elegir modelo.

**Decisión (Juan):** la herramienta de fotos (`infer.py`) vuelve a `runs/combined/final_s0`. Se pierde
el 0 g para comidas ausentes (§3.10), que importa menos porque el usuario nombra lo que hay.

### 3.14 Búsqueda de nutrientes por nombre (2026-12-21)

El nombre que escribe el usuario se usa para elegir los nutrientes por gramo. Antes se buscaba
solo entre los 570 alimentos del atlas con foto (+ Nutrition5k), por similitud de texto + palabras
en común, y fallaba en cosas comunes (§3.13). Ahora (`src/food_nutrition/food_table.py`):
- **Tabla:** los 1.057 alimentos de la base de Smart24Food con composición argentina (no solo los
  que tienen foto), sus sinónimos ("Huevo duro"), y los ingredientes de Nutrition5k. Fuera: comida
  rápida, suplementos y nombres con marca en las categorías propensas (bebidas, golosinas, yogures...).
- **Puntaje:** similitud SigLIP 2 + palabras de la consulta presentes (las de preparación pesan 0,3)
  − palabras que el candidato agrega sin que se pidieran (las de preparación pesan poco, "crudo" nada:
  si no se aclara, gana lo simple) − penalización fuerte a formas secas/en polvo no pedidas (el puré
  instantáneo tiene ~4 veces las kcal/g del real) + bonus si empiezan con la misma palabra. Palabras
  normalizadas: sin tildes, sin plural, sin vocal final (asado = asada, tomates = tomate).

Evaluación (`scripts/eval_food_lookup.py`, `reports/food_lookup.md`): 30 nombres para ajustar los
pesos y 20 de control escritos a la vez y no usados al ajustar. Tres patrones de aceptación se
ampliaron tras la primera corrida porque rechazaban respuestas correctas (marcados en el script).

| | Antes | Ahora | Ahora, correcta entre las 3 opciones mostradas |
|---|---|---|---|
| Ajuste (30) | 57% | **87%** | 97% |
| Control (20) | 61% | **94%** | 100% |

La búsqueda de pesos dio una meseta (varias combinaciones con 87%): el método no depende de afinar
números. Fallas que quedan: "puré de papa" (la base no tiene puré casero, solo instantáneo),
"torta de chocolate" → torta frita, "huevo picado" → huevo frito, "empanada de carne" → empanadas de
Nutrition5k. En las 6 fotos reales: 22 de 24 comidas con nutrientes correctos (antes 17); la torta
de chocolate la acertaba el método viejo ("chocolate cake") y el nuevo no (queda como alternativa).

### 3.15 Desayuno con cantidades conocidas: 3 huevos fritos y 2 tostadas (2026-12-21)

Dos fotos del mismo plato (desde arriba y a 45°, verticales 3:4), sin balanza pero con unidades
conocidas. Referencia por unidades: huevos ~150 g (la base da 60 g por huevo frito mediano con
aceite; 46–62 g por huevo), tostadas de pan de molde integral ~50 g (25 g la rodaja) → ~200 g y ~410 kcal.

| Foto (recorte al centro) | Huevos | Tostadas | kcal |
|---|---|---|---|
| Desde arriba | 99 g (−34%) | 47 g (−6%) | 370 |
| A 45° | **262 g (+75%)** | 54 g | 709 |

- **Mismo plato, dos fotos: 99 g vs 262 g de huevo.** El plato es chico (de postre) y a 45° el
  recorte lo hace llenar el cuadro: sin referencia de tamaño, el modelo no sabe la escala.
- **"Tostadas integrales" de la base son las de paquete** (3,4 g la unidad, 3,9 kcal/g); unas
  tostadas de pan de molde rondan 2,5 kcal/g, así que las kcal de pan salen ~50% altas.
- La "torta de chocolate" de §3.13 era un **brownie proteico** (receta propia): ni el método viejo
  ("chocolate cake") ni el nuevo ("torta frita") podían acertar sus nutrientes, y la estimación
  visual de Claude también lo identificó mal.

Conclusión de producto: el usuario tiene que poder **corregir** (elegir otra opción de la tabla o
cargar los nutrientes de su receta/etiqueta) y, en comidas contables (huevos, tostadas, empanadas),
**dar la cantidad**: con el peso por unidad de la base, 3 huevos × 60 g es mejor que lo que ve el modelo.

### 3.16 Correcciones del usuario en la herramienta (2026-12-21)

`infer.parse_food` + `Estimator.grams`: por comida, el usuario puede dar **cantidad** ("3 huevos
fritos" → 3 × peso por unidad de la base; 390 nombres lo tienen), **gramos pesados** ("150 g de
arroz"), **elegir otra comida de la tabla** para los nutrientes ("tostadas @ Pan de molde con salvado
(rodaja)") o **cargar sus nutrientes por 100 g** ("brownie proteico [kcal=350 prot=25 unidad=60]").
El modelo igual se consulta y sus gramos quedan a la vista. Desayuno de §3.15 corregido: 230 g y
456 kcal (antes 146 g / 370 kcal desde arriba y 316 g / 709 kcal a 45°).

### 3.17 Interfaz local para la herramienta de fotos (2026-12-21)

Hasta acá la herramienta solo existía por línea de comandos (`scripts/predict_photo.py`). Ahora hay
una app web local con **Gradio** (Apache 2.0, única dependencia nueva):

```bash
uv run scripts/app.py          # http://127.0.0.1:7860, solo esta computadora
uv run scripts/app.py --lan    # también desde el celular, en la misma red (avisa que cualquiera en la red puede entrar)
```

Qué hace:
- **Foto** (subir, cámara o portapapeles) y al lado **el recorte 4:3 apaisado que ve el modelo**; si la
  foto es vertical, avisa que se pierde arriba y abajo y que conviene sacarla horizontal.
- **Lista de comidas** (3 filas, hasta 8 con "+ Agregar comida"): nombre, cantidad, gramos pesados,
  desplegable con la comida de la tabla para los nutrientes (al salir del nombre muestra las 3 mejores
  de `Lookup.match` y se puede buscar en toda la tabla escribiendo) y nutrientes propios por 100 g +
  peso por unidad. Se arma `FoodSpec` directo, sin pasar por texto. "Sugerir comidas" usa
  `Estimator.suggest` y avisa que es zero-shot y poco confiable.
- **Resultado**: tabla por comida con gramos, de dónde salen (modelo / cantidad × unidad / pesado), los
  gramos del modelo como referencia, kcal, grasa, carbohidratos, proteína y la comida de la tabla; la
  fila "invisible (aceite, sal)"; totales; botón para descargar el JSON (mismo formato que `--json`).
- **Guardar en el set propio**, solo si todas las comidas tienen gramos pesados: copia la foto a
  `data/own/fotos/<plato>_<arriba|45>.jpg` con el siguiente número libre (mira fotos y CSV) y agrega las
  filas a `data/own/pesadas.csv` (lo crea con encabezado si no existe; en `notas` queda la cantidad o la
  comida de la tabla elegida). Nunca sobrescribe, y no deja guardar dos veces la misma foto con las mismas comidas.
- Panel **"Cómo sacar la foto"** con las pautas (horizontal, plato a 1/2–2/3 del cuadro, arriba o 45°,
  cubiertos al lado, luz pareja, un plato, antes de comer; cantidad en lo contable y pesar si se puede).

Cambios de código:
- La lógica está en `src/food_nutrition/ui.py` (funciones puras: fila → `FoodSpec`, opciones del
  desplegable, tabla de resultados, siguiente id de plato, guardar) con 8 tests en `tests/test_ui.py`
  (25 tests en total, todos pasan). `scripts/app.py` es solo la interfaz.
- El `Estimator` se carga **una vez** al arrancar. `text_queries.encode` ahora carga SigLIP 2 una sola
  vez por proceso y en **GPU si hay** (antes lo recargaba en CPU en cada llamada); `suggest` usa el
  mismo modelo. `infer.Item` guarda los gramos del modelo (`model_grams`) aunque se usen los del usuario.
- Analíticas de Gradio apagadas y `share=False`: nada sale de la computadora.

Prueba (app levantada en segundo plano, requests con `gradio_client`, foto `p007_arriba.jpg`, guardado
contra una carpeta temporal para no tocar `data/own`): ~0,1 s por estimación en GPU.

| Pedido | Huevos | Tostadas | Total | kcal |
|---|---|---|---|---|
| Solo nombres (modelo) | 78 g | 45 g | 123 g | 323 |
| 3 huevos + 2 tostadas @ Pan de molde con salvado | 180 g (3 × 60) | 50 g (2 × 25) | 230 g | **456** (igual que §3.16) |

Además: el aviso de foto vertical sale para esta foto (es 3:4), "Sugerir comidas" da fried eggs /
poached eggs / eggs / … / toast, guardar sin gramos pesados se rechaza, y dos guardados seguidos dan
`p001` y `p002` sin pisarse. Con la búsqueda de texto en GPU los gramos cambian <0,5% respecto de todo
en CPU (78,4 vs 78,6 g; viene del backbone en bf16 en GPU, que ya era así).

Pendiente / no probado: el modo `--lan` desde un celular real (sí se probó que sin `--lan` escucha
solo en 127.0.0.1). La cámara en vivo del navegador del celular exige HTTPS, así que en `--lan` hay que
usar "subir" y elegir la cámara del teléfono. Al arrancar, `transformers`/`timm` siguen consultando
Hugging Face por actualizaciones de los modelos ya descargados (como antes en la línea de comandos);
con `HF_HUB_OFFLINE=1` no lo hacen.

### 3.18 La app, rediseñada con el estilo de Plato (2026-12-23)

Juan quería la app "extremadamente facha", con el diseño de su app anterior **Plato** como referencia
(`~/Documents/Juan/plato`: PWA en React). Con Gradio no se llega a ese nivel (temas y CSS sobre
componentes ajenos), así que se reemplazó por una página propia, sin build:
- **Servidor:** `src/food_nutrition/web/server.py`, una API JSON chica con FastAPI (subir foto,
  buscar en la tabla, sugerir, estimar, guardar en el set propio) sobre la misma lógica de
  `infer.py` y `ui.py`. El modelo corre de a un pedido por vez. Gradio sale de las dependencias;
  entran `fastapi`, `uvicorn` y `python-multipart` (ya estaban instaladas como dependencias de Gradio).
- **Página:** `src/food_nutrition/web/static/` (HTML, CSS y JS a mano). El lenguaje visual de Plato:
  fondo pizarra oliva, Young Serif para los títulos y el número de kcal, Onest para el resto, amarillo
  "yema" para las kcal y la acción principal, y un color fijo por macro (siempre con su nombre). Las
  fuentes (licencia OFL) se copiaron de Plato al proyecto: la página no pide nada a internet.
- **Lo distintivo:** la foto muestra **el recuadro 4:3 que mira el modelo** y oscurece lo que queda
  afuera (en una foto vertical se ve enseguida que la tostada y un huevo quedan fuera), y el resultado
  abre con las kcal en un número gigante, las tres macros y una barra por alimento.
- Por alimento: "La estima la foto" / "Cantidad" (muestra la cuenta, por ejemplo 3 × 60 g = 180 g) /
  "Lo pesé"; tocando la comida de la tabla se abre una hoja para buscar otra o cargar valores propios
  por 100 g. Si se cambia algo después de calcular, el resultado se atenúa y el botón pasa a "Recalcular".
- Tema claro automático si el sistema lo pide; respeta "reducir movimiento"; en celular, una columna
  con "Calcular" fijo abajo.

Prueba en el navegador con `p007_arriba.jpg`: 3 huevos fritos por cantidad + 2 tostadas por cantidad
con "Pan de molde con salvado (rodaja)" elegido en la hoja → **230 g y 456 kcal**, igual que la línea
de comandos (§3.16). 25 tests pasan (los de ayuda de Gradio se cambiaron por tests del recuadro, las
fuentes de nutrientes y las macros del servidor).

### 3.19 La escala: el tamaño real del plato (2026-12-23)

Idea de Juan: que el usuario diga cuánto mide su plato (puede tener varios) y la app le pregunte en
cuál está la comida, para que el modelo entienda la escala.

**Diagnóstico, prueba de zoom** (`scripts/zoom_test.py`, `reports/zoom_test.md`): las 397 fotos del
atlas de comidas nunca vistas (modelo `runs/combined_v2/base_s0`, como el de la app), simulando la
foto sacada de más cerca (recortar el centro) o de más lejos (agrandar el lienzo con el color de la mesa).

| Zoom | 0,6× | 0,8× | 1× | 1,25× | 1,5× | 2× |
|---|---|---|---|---|---|---|
| Gramos / gramos a 1× (mediana) | 0,69 | 0,86 | 1 | 1,23 | 1,46 | 1,98 |
| Error contra el peso real | 41% | 27% | **21%** | 31% | 47% | 93% |

Los gramos siguen al zoom casi uno a uno (menos que el área, s², así que algo usa del contexto): **la
distancia de la foto sola duplica o cuadruplica el error**. Todas las fotos del atlas salieron del
mismo montaje, así que el modelo aprendió la escala de ese montaje.

**Corrección sin reentrenar** (`src/food_nutrition/scale.py`): con el diámetro real del plato y dónde
está en la foto, se recorta y escala la foto para que cada centímetro tenga los píxeles del atlas
(13,8 px/cm en la entrada de 448 px), centrada en el plato; lo que cae fuera de la foto se completa
con el color del borde. El plato del atlas ocupa ~318 de 448 px; su tamaño real no está documentado
y se estimó en **~23 cm** con el tenedor (~19,5 cm, acortado por la vista a ~41°). Un error ahí solo
multiplica todos los gramos por una constante, a calibrar con los platos pesados.

**Tus huevos** (mismo plato en dos fotos, diámetro estimado 21 cm con la tostada como regla):

| | Desde arriba | A 45° | Diferencia |
|---|---|---|---|
| Recorte de siempre | 78 g | 170 g | 2,2× |
| Con el plato a 21 cm | 86 g | 107 g | **1,24×** |

La escala corrige la mayor parte de la diferencia entre fotos. El valor absoluto sigue bajo (~150 g
reales de huevo): falta calibrar con platos pesados (y medir el plato de verdad).

**En la app:** "¿En qué plato?" con los platos guardados del usuario (nombre, diámetro, tipo; en
`data/own/platos.json`, se recuerda el último), "Nuevo plato" y "Sin plato". Con un plato elegido
aparece un óvalo para ajustar al borde (mover, ancho, alto; también con teclado) y el recuadro del
modelo se recalcula en vivo. Al guardar en el set propio, la marca del plato queda en `notas`
(`plato=21cm@cx,cy,ancho`) para evaluar y reentrenar después. 26 tests pasan.

Siguiente: con los platos pesados de Juan, calibrar la constante y medir el error real con y sin
plato; después, reentrenar con zoom variable y el diámetro como dato de entrada.

### 3.20 La app, más extrovertida; arranca sin internet; aviso de unidades (2026-12-24)

Juan pidió algo igual de minimalista y con los mismos colores, pero más llamativo. Un solo motivo, el
plato visto desde arriba:
- **Portada:** anillos finos de plato y en el centro un disco "yema" con una cámara (como el obturador
  de Plato), con el título "¿Qué hay en el plato?" debajo.
- **Resultado:** las kcal dentro de un **anillo-plato** que se reparte en proteínas, carbohidratos y
  grasas con sus colores fijos (se dibuja una vez al aparecer); las macros al lado, con su nombre.
- **Foto:** después de calcular, cada comida aparece como etiqueta sobre la foto con sus gramos.
- Arreglos: en celular la columna de la foto se pasaba del ancho de la pantalla (la imagen imponía su
  ancho natural); la animación del anillo y del número usa temporizadores para no quedar vacía en una
  pestaña en segundo plano.

**Privacidad:** la app consultaba a Hugging Face al arrancar (avisos "unauthenticated requests to the
HF Hub"), aunque los modelos ya estaban descargados. `scripts/app.py` ahora fija `HF_HUB_OFFLINE=1`:
arranca solo con la copia local y la página puede decir "todo se calcula en esta computadora" sin mentir.

**Trampa encontrada al probar:** "2 tostadas" por cantidad, con la comida que la tabla elige sola
("Tostadas integrales", las de paquete, 3,4 g la unidad), da **7 g**; la foto decía 46 g. En un déficit
eso subestima lo que se come. Ahora, si los gramos por cantidad y los de la foto difieren más de 3
veces, el resultado avisa que se revise la comida de la tabla.

## 4. Correcciones metodológicas (y por qué importan)

| Problema detectado | Corrección |
|---|---|
| El mejor L2 del probe quedó en el borde de la grilla | Se amplió la grilla (0, 1e-6, 3e-6) hasta que el óptimo quedó adentro |
| El bootstrap de AP con platos repetidos **infla** el AP: el IC salía corrido (0,660 en [0,635, 0,717]) | IC = estimación ± 1,96 × error estándar del bootstrap |
| *Layer-wise decay* con el mismo factor favorecía a ViT (ConvNeXt tiene 20 niveles, ViT 13: la base de ConvNeXt recibía el 0,4% del LR y la de ViT el 3%) | Se fija el mismo LR relativo en la base (3%) y se deriva el factor según la profundidad |
| ConvNeXt-22k tuvo su mejor LR en el borde de la grilla (3e-4) | Se agregó 1e-3 **para los tres** (mismo esfuerzo): resultó una meseta |
| Bootstrap de AP: remuestrear platos en vez de dishes | Los escaneos del mismo plato no son independientes |
| Rotaciones de 90° en imágenes 4:3 | Solo flips + rotación leve |
| pandas 3 entrega arrays de solo lectura | Copia explícita antes de pasar a torch |
| El máximo de un barrido (LR u Optuna) sobreestima: semilla 0 en 0,794 vs media 0,783; trial #54 en 0,159 vs media 0,163 | Reportar siempre la media de 3 semillas, no el mejor valor de la búsqueda |
| El script de semillas no reentrenaba la semilla 0 con checkpoint | El Modelo B usa los pesos de la semilla 1 (documentado); para el futuro, guardar pesos también en el barrido |
| Ninguna selección mira test | Toda comparación se hace en val; test se evalúa una vez al final |

---

- **Selección de época con objetivos que el modelo no puede alcanzar (§3.6).** Si se esconden queries,
  el total contra el que se elige la época tiene que excluirlas; si no, se eligen épocas que
  compensan inflando lo demás. Detectado por la época elegida (11 vs ~35) y corregido antes de
  interpretar.

## 5. Registro de decisiones

| # | Decisión | Opciones consideradas | Quién | Por qué |
|---|---|---|---|---|
| D1 | Repo clonado en `~/Projects` | otra carpeta | Juan | |
| D2 | Val agrupado por plato físico | aleatorio por `dish_id` | Juan | Evita una fuga del 72% |
| D3 | Val = 15% de train | 10% | Juan | ~410 platos, comparable con test (507) |
| D4 | Visible si ≥ 3 g o ≥ 2% | ≥ 5 g o ≥ 5%; ≥ 1 g | Juan | 98,4% de las kcal con 4,5 etiquetas por plato |
| D5 | Clase propia si ≥ 20 platos de train; si no, `other` | 10; 50 | Juan | Con < 20 casi no se aprende y val tendría 2–3 ejemplos |
| D6 | `deprecated` → `other`; `plate only` = sin etiquetas | | Juan | El usuario aclara lo desconocido; "todo apagado" = sin comida |
| D7 | Eliminar el plato de 2.991 g de arroz | corregir a 29,91 g | Juan | No sabemos cuánto tiene realmente |
| D8 | Cafe2 = test fuera de distribución | entrenar con él | Claude (delegado) | Mide la generalización a otro menú; comparable con el paper |
| D9 | Quitar de train los escaneos que comparten plato con test | dejarlos | Juan | Test limpio |
| D10 | Primero linear probe de todos, después fine-tuning | fine-tuning directo | Juan | Línea base barata y comparación justa |
| D11 | mAP macro y F1 reportados a la par | uno solo | Juan | |
| D12 | Fine-tuning de los tres backbones | solo dos | Juan | Separa arquitectura de preentrenamiento |
| D13 | Barrido de 3 LR (luego 4) por backbone | receta fija; Optuna | Juan | El LR es lo más sensible; Optuna se reserva para B |
| D14 | 3 semillas por configuración final | 1 | Juan | Las diferencias (~0,01) son del tamaño del ruido |
| D15 | BCE, y después ASL como ablation | ASL directo | Juan | Medir el aporte de cada cosa |
| D16 | Profundidad: DA-V2 relativa y métrica (Optuna elige) + sensor como techo | solo DA-V2 relativa; sensor | Juan | Las fotos de celular no tienen sensor |
| D17 | Objetivo: masa y kcal por igual | solo kcal; solo gramos | Juan | 5 g de aceite = 44 kcal |
| D18 | Optuna con 60 trials | 30; 120 | Juan | Equilibrio entre exploración y sobreajuste a val |
| D19 | Ganador del Modelo A = mayor val mAP promedio de 3 semillas | | Claude | Regla fija, definida antes de ver los resultados |
| D20 | Query "hidden" en el Modelo B | ignorar lo invisible | Claude | Si no, subestima siempre ~1–2% |
| D21 | No agregar por ahora un baseline de regresión directa sobre nuestro split | agregarlo para comparar con justicia | Juan | Pospuesto; queda como idea si se escribe un paper |
| D22 | Modelo B de punta a punta con arranque en caliente (LP-FT) | entrenar desde cero con el backbone descongelado | Claude | Más estable y más barato; la época 0 sirve de control exacto |
| D23 | Barrer lr {3e-5, 1e-4} × BCE auxiliar {0, 1} con 1 semilla y luego 3 semillas para la ganadora | Optuna de nuevo | Claude | Cada corrida tarda ~10 min; las dos perillas que más pueden romper el backbone |
| D24 | Medir la fuga reentrenando con un split aleatorio por plato del mismo conjunto de platos | creerle a la comparación directa con DPF | Juan (propuesto por Claude) | Explica la brecha con DPF; usa solo train+val, test sigue intacto |
| D25 | v2 liviana: una sola red (ConvNeXt-T) con vocabulario abierto por embeddings de texto precalculados; VLM solo offline como profesor | VLM (Qwen3-VL-8B) en cada foto | Juan | Un VLM es ~300 veces más grande y pide servidor; la red única ya rindió igual que dos modelos (§3.4) |

### Ideas para un posible paper (anotadas el 2026-12-17, sin decidir)
Con el estado actual no se le gana al estado del arte (DPF-Nutrition: 14,7% kcal / 10,6% masa).
Aportes propios que sí tenemos:
1. Auditoría de fuga por escaneos incrementales (72% con un split aleatorio) y heurística de agrupación.
2. Sistema interpretable (ingredientes + gramos) y corregible: curva de error según las correcciones del usuario.
3. Comparación sistemática de fuentes de profundidad con el mismo modelo (sensor / DA-V2 relativa / métrica / ninguna).
4. Rigor estadístico: bootstrap por plato, 3 semillas, sesgo de la semilla usada para elegir el LR.

Faltaría: evaluación en test, baseline de regresión directa en nuestro split, verificar los papers
de 2025–26 y redactar. Destino posible: un workshop (MetaFood @CVPR, MADiMa @ACM MM) o arXiv.

---

## 6. Estado y resultados pendientes

**Fases 2 y 3 completadas en val** (pipeline desatendido `scripts/run_phase2_to_3.sh`,
2026-12-17 de 19:05 a 20:28 tras la espera, sin errores; resumen en
`reports/pipeline_2026-12-17.log`). Test **todavía sin tocar**.

Posibles mejoras, por orden de impacto esperado (sin decidir):
1. Entrenar el Modelo B descongelando el backbone (end-to-end), como DPF. **Hecho (§3.4): ayuda ~1 punto.**
5. Medir cuánto infla un split ingenuo los números del estado del arte. **Hecho (§3.5): el split aleatorio baja el error ~7 puntos.**
2. Un encoder de profundidad más fuerte o a mayor resolución, o DA-V2 Base (licencia NC).
3. Reducir los errores del Modelo A: umbrales, más resolución, más datos (MM-Food-100K).
4. Promediar semillas y aplicar flips en inferencia (TTA).

Pendiente para la comparación final con el estado del arte:
- Evaluar **una sola vez en test** (507 platos) y en test_cafe2.
- Reportar el sistema completo **también sin la ayuda del usuario** (`other` con la densidad
  media de train), para que la comparación con los papers sea justa (ver `ESTADO_DEL_ARTE.md`).
- Verificar en las tablas originales los números 2025–2026 antes de citarlos.

**Próximo paso propuesto (2026-12-18): v2 para comida argentina.** Análisis de licencias
(materia vs producto), datasets que sirven y arquitectura en
[`PLAN_V2_COMIDA_ARGENTINA.md`](PLAN_V2_COMIDA_ARGENTINA.md). Decisión (D25): una sola red liviana
con vocabulario abierto vía embeddings de texto precalculados (sin VLM en la app); datos de
licencia comercial (Nutrition5k, Intake24, ASA24) para la versión producto. Se reutiliza casi
todo el v1. Próximo paso: queries de texto + ingredientes escondidos (solo Nutrition5k).

*Esta sección se actualiza con los resultados al terminar.*

## 7. Historial de commits
| Commit | Fecha | Contenido |
|---|---|---|
| `3c1f0e9` | 2026-12-17 12:26 | Fase 1: datos y exploración |
| `6bfccbd` | 2026-12-17 15:35 | Decisiones de la Fase 1: splits limpios y etiquetas del Modelo A |
| `07e61a6` | 2026-12-17 15:55 | Linear probe de tres backbones |
| `be988c5` | 2026-12-17 18:07 | Código del fine-tuning del Modelo A y del pipeline del Modelo B |
| `98fe258` | 2026-12-17 18:21 | Bitácora y exportación de resultados |
| `41aca7e` | 2026-12-17 19:35 | Estado del arte de Nutrition5k |
