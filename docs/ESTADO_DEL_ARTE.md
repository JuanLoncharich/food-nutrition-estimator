# Estado del arte en Nutrition5k (para la comparación final)

Recopilado el 2026-12-17. Métrica común: **PMAE** = MAE / media del valor real × 100, la misma
que usamos nosotros (`%MAE` en nuestros reportes). Los números en formato máquina están en
[`sota_nutrition5k.csv`](sota_nutrition5k.csv).

## Verificados en las tablas originales

### Nutrition5k (Thames et al., CVPR 2021), Tabla 3
InceptionV2 preentrenado en JFT-300M, 256×256 con recorte central. El test es el 10% de los
platos, separado por plato (como nuestro split). Los modelos con profundidad usan el subconjunto
cenital RGB-D y el sensor real. **Ojo:** las filas "2D" usan cuadros de los videos laterales,
no la foto cenital.

| Método | kcal | masa | grasa | carb | proteína |
|---|---|---|---|---|---|
| Baseline (predecir la media) | 150,8 / 60,2% | 124,6 / 58,5% | 8,2 / 67,6% | 12,5 / 62,1% | 10,5 / 62,1% |
| 2D direct prediction | 70,6 / 26,1% | 40,4 / 18,8% | 5,0 / 34,2% | 6,1 / 31,9% | 5,5 / 29,5% |
| Depth as 4th channel (sensor) | 47,6 / 18,8% | 40,7 / 18,9% | 2,27 / 18,1% | 4,6 / 23,8% | 3,7 / 20,9% |
| Volume scalar (sensor) | 41,3 / 16,5% | 29,4 / 13,7% | 3,0 / 25,5% | 4,5 / 22,0% | 5,2 / 31,1% |

Otros datos del paper:
- **Modelo independiente de la porción, con la masa real dada:** kcal/g con 9,5% de PMAE.
  Equivale a "saber exactamente cuánto hay", así que no es comparable con un sistema completo.
- **Humanos**, error porcentual en masa total sobre 10 imágenes de test: **no nutricionistas
  53%, nutricionistas 41%**.
- El paper tiene inconsistencias internas: la Tabla 4 da 29,5% de masa solo-imagen contra el
  18,8% de la Tabla 3, y la sección 4.5 habla de "18,7% → 13,7%". Lo mejor es citar la Tabla 3.

### DPF-Nutrition (Han et al., arXiv 2310.11702, 2023), Tabla 2
Monocular: la profundidad la **predice** DPT a partir del RGB, sin sensor. Usa las 3,5k imágenes
de Nutrition5k con un split 5:1 propio (no el oficial), entrada 336×448 como la nuestra, ResNet101
preentrenado en Food2K y sin limpieza de datos.

| Entrada | Método | kcal | masa | grasa | carb | proteína | PMAE medio |
|---|---|---|---|---|---|---|---|
| RGB-D (sensor) | Google-Nutrition-depth (Thames 2021) | 47,6 / 18,8% | 40,7 / 18,9% | 2,27 / 18,1% | 4,6 / 23,8% | 3,7 / 20,9% | 20,1% |
| RGB-D (sensor) | RGB-D Nutrition (Shao 2023) | 38,5 / 15,0% | 21,6 / 10,8% | 3,0 / 23,5% | 4,43 / 22,4% | 3,69 / 21,0% | 18,5% |
| Monocular | Swin-Nutrition (Shao 2022, replicado por DPF) | 41,5 / 16,2% | 27,5 / 13,7% | 3,21 / 24,9% | 4,32 / 21,8% | 4,47 / 25,4% | 20,4% |
| Monocular + profundidad predicha | **DPF-Nutrition** | **37,9 / 14,7%** | **21,2 / 10,6%** | 2,92 / 22,6% | 4,09 / 20,7% | 3,56 / 20,2% | **17,8%** |

Ablation de DPF (Tabla 3): solo RGB 21,1% de PMAE medio; solo profundidad 38,6%; RGB +
profundidad con fusión directa 19,0%. **Que la profundidad predicha ayude es precisamente lo que
medimos con "DA-V2 vs sin profundidad".**

## Sin verificar todavía (resúmenes de terceros, 2024–2026)
Hay que leer cada tabla original antes de citarlos en el informe.

| Método | kcal | masa | grasa | carb | proteína | Fuente |
|---|---|---|---|---|---|---|
| Task-specialized multimodal fusion (2026, ACM Multimedia Systems) | 12,8% | 10,1% | 21,1% | 18,9% | 16,2% | resumen de búsqueda |
| RDINet (RGB-D + ingredientes) | 14,9% | 11,2% | 19,7% | 18,9% | 19,5% | resumen de búsqueda |
| IGSMNet / NuNet / DSDGF-Nutri | 12,2% / 12,8% / 13,0% | | | | | encuesta de 2026 |
| NutriVision (arXiv 2609.33076, una imagen) | PMAE medio 16,5% (otra corrida: 13,6 ± 0,1%) | | | | | resumen de búsqueda |

**Reconocimiento de ingredientes (Modelo A):** no hay un benchmark estándar de mAP en
Nutrition5k. La referencia más cercana es Ismail & Yuan 2022 (arXiv 2210.14147), que no verifiqué.

## Cómo comparar con justicia (para el informe)
1. **Mismo test:** nosotros usamos el depth-test oficial (507 platos). Thames usa su propio 10% y
   DPF un 5:1 propio, así que las diferencias de 1–2 puntos están dentro del ruido del split.
2. **Fuente de profundidad:** nuestra fila con DA-V2 se compara con DPF-Nutrition (monocular +
   profundidad predicha); nuestra fila "sensor" (el techo), con Thames-depth y Shao-RGB-D.
3. **`other`:** en nuestro sistema completo la densidad de `other` sale de la respuesta del
   usuario, y eso es información extra que los papers no tienen. **Para comparar con justicia hay
   que reportar además una variante sin usuario,** donde `other` usa la densidad media de train.
4. **Limpieza:** nosotros sacamos 1 error de etiqueta y 15 escaneos que compartían plato con test.
   DPF no limpió nada. Thames separa por plato, como nosotros.
5. **Ventaja estructural nuestra:** el sistema predice ingredientes + gramos, así que es
   interpretable y corregible por el usuario. Los papers predicen totales directamente.

## Fuentes
- Thames et al. 2021, Nutrition5k: https://arxiv.org/abs/2103.03375 (Tabla 3, Tabla 4, §4.5)
- Han et al. 2023, DPF-Nutrition: https://arxiv.org/abs/2310.11702 (Tablas 1–3)
- Shao et al. 2023 (RGB-D Nutrition) y 2022 (Swin-Nutrition): citados vía DPF-Nutrition
- Sin verificar: https://dl.acm.org/doi/abs/10.1007/s00530-026-02548-8 ·
  https://www.researchgate.net/publication/399363748 · https://arxiv.org/pdf/2609.33076 ·
  https://www.sciencedirect.com/science/article/pii/S1566253526004987 · https://arxiv.org/abs/2210.14147
