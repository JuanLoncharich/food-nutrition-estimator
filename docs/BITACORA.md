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
- *(Pendiente: 3 semillas por backbone, el ablation de ASL y la elección final; ver §6.)*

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
| Ninguna selección mira test | Toda comparación se hace en val; test se evalúa una vez al final |

---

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

---

## 6. Estado y resultados pendientes

En curso (pipeline desatendido `scripts/run_phase2_to_3.sh`, log en `runs/pipeline.log`):
1. Semillas 1 y 2 del mejor LR de cada backbone → tabla media ± desvío.
2. ASL con el backbone ganador (3 semillas).
3. Elección del Modelo A, umbrales por clase y extracción de features.
4. Optuna, 60 trials.
5. Corridas finales del Modelo B: DA-V2 vs sensor vs sin profundidad, 3 semillas, en val.

Pendiente para la comparación final con el estado del arte:
- Evaluar **una sola vez en test** (507 platos) y en test_cafe2.
- Reportar el sistema completo **también sin la ayuda del usuario** (`other` con la densidad
  media de train), para que la comparación con los papers sea justa (ver `ESTADO_DEL_ARTE.md`).
- Verificar en las tablas originales los números 2025–2026 antes de citarlos.

*Esta sección se actualiza con los resultados al terminar.*

## 7. Historial de commits
| Commit | Fecha | Contenido |
|---|---|---|
| `3c1f0e9` | 2026-12-17 12:26 | Fase 1: datos y exploración |
| `6bfccbd` | 2026-12-17 15:35 | Decisiones de la Fase 1: splits limpios y etiquetas del Modelo A |
| `07e61a6` | 2026-12-17 15:55 | Linear probe de tres backbones |
| `be988c5` | 2026-12-17 18:07 | Código del fine-tuning del Modelo A y del pipeline del Modelo B |
