# Plan v2: comida argentina, licencias y arquitectura

Escrito el 2026-12-18. Contexto: el sistema v1 (Modelo A de 95 clases + Modelo B) funciona sobre
Nutrition5k, una cafetería de California. Para usarlo con comida argentina (milanesas, guiso,
empanadas) hace falta reconocer comida fuera de esas 95 clases y estimar sus gramos. Este
documento filtra datos y modelos por licencia (para la materia y para un eventual producto) y
propone cómo adaptar lo que ya tenemos.

**Versión vigente: §2 en adelante (red liviana, sin VLM en la app).**

> **No es asesoramiento legal.** Las licencias se verificaron en fuentes públicas el
> 2026-12-18. Varias tienen datos contradictorios o sin confirmar en el archivo LICENSE
> original. Antes de vender algo, hay que revisar cada licencia en su fuente y consultar a
> alguien que sepa.

## 1. Filtro por licencia

✅ sirve · ⚠️ sirve con condiciones o sin confirmar · ❌ no sirve · ❓ desconocida (preguntar)

### Datos con imágenes y gramos

| Dataset | Qué tiene | Licencia | Materia | Producto |
|---|---|---|---|---|
| **Nutrition5k** | 5k platos cenitales RGB-D, gramos por ingrediente (555 ingredientes) | CC BY 4.0 (según mirrors; confirmar el LICENSE del repo de Google) | ✅ | ✅ con atribución |
| **Intake24**, fotos de porciones | >2.500 fotos de porciones con peso conocido, de >2.800 alimentos (británicos) | Open Government Licence (UK) | ✅ | ✅ con atribución |
| **ASA24**, fotos de porciones | >17.000 imágenes de porciones ligadas a FNDDS (USDA), hechas por Baylor y Westat | "freely available for use" (NCI); sin licencia formal | ✅ | ⚠️ confirmar términos con NCI |
| **Smart24Food Atlas** | 3.327 imágenes de 600 alimentos argentinos (series de ~5 porciones pesadas), 45° con tenedor y cuchillo; base de datos SQLite de 1,3 MB en la app web | **CC BY 4.0** para el material original ([licencia](https://smart24food.uap.edu.ar/atlas/license/es.html), verificada 2026-12-18); las fotos de **productos de marca** quedan excluidas | ✅ | ✅ con atribución, sin las de marca |
| Food Portion Benchmark (FPB) | 14k imágenes, 138 clases, pesos de laboratorio | CC BY-NC 4.0 | ✅ | ❌ |
| NutritionVerse-Real / 3D | 889 fotos reales / 105 modelos 3D con peso | CC BY-NC-SA 4.0 | ✅ | ❌ |
| NutritionVerse-Synth | 85k imágenes sintéticas | sin licencia explícita (derivado de NV-3D, NC) | ⚠️ | ❌ |
| MetaFood3D | ~640 objetos 3D con peso y nutrientes | ❓ no encontrada | ❓ | ❓ |
| MM-Food-100K | 100k fotos con porción y nutrientes | OpenRAIL-M no comercial en HF (el paper dice CC BY-SA: inconsistente) | ✅ | ❌ sin licencia aparte |

### Tablas de composición (gramos → nutrientes)

| Tabla | Licencia | Producto |
|---|---|---|
| USDA FoodData Central | CC0 / dominio público | ✅ |
| ARGENFOODS (UNLu) / SARA2 (Ministerio de Salud) | sin confirmar | ⚠️ preguntar; ARGENFOODS es la más fiel a la comida local |

### Modelos

| Modelo | Para qué | Licencia | Producto |
|---|---|---|---|
| ConvNeXt-T **DINOv3** (nuestro Modelo A actual) | backbone de imagen | DINOv3 License (Meta): uso comercial permitido, pero licencia propia con indemnidad y obligación de redistribuir el texto | ⚠️ revisión legal |
| DINOv2 ViT-S | backbone de imagen | Apache 2.0 | ✅ (en nuestro val rindió 0,733 vs 0,783 de mAP) |
| ConvNeXt-T ImageNet-22k | backbone de imagen | código MIT; pesos entrenados en ImageNet (zona gris habitual) | ⚠️ |
| SigLIP 2 | texto ↔ imagen alineados (queries por nombre) | Apache 2.0 | ✅ |
| SAM 2 | máscaras de cada comida | Apache 2.0 | ✅ |
| Depth Anything V2 **Small** | profundidad monocular | Apache 2.0 (Base y Large son NC) | ✅, pero no aportó (§3.4) |
| **Qwen3-VL** | VLM abierto: qué comidas hay, cajas | Apache 2.0 | ✅ |
| Gemma 4 / Gemma 3 | VLM abierto | Gemma 4 reportado como Apache 2.0; Gemma 3 con términos propios | ⚠️ |
| Claude / GPT / Gemini por API | VLM | términos del proveedor: uso comercial permitido, cuesta por llamada | ✅ con costo |

**Regla práctica:** diseñar para que la versión de producto se pueda entrenar **solo con datos ✅**
(Nutrition5k + Intake24 + ASA24 + lo que se consiga con licencia). Los datos NC se usan en la
materia para experimentos y comparaciones, en entrenamientos separados, sin mezclarlos en los
pesos que se venderían.

## 2. Decisión: una sola red liviana, sin VLM en la app (2026-12-18)

Un VLM (Qwen3-VL-8B: ~8.000 M de parámetros, ~16 GB, segundos por foto, servidor con GPU) es
demasiado pesado para inferencia. **La app corre una sola red chica** (ConvNeXt-T, ~28 M de
parámetros, milisegundos por foto, exportable a celular). El vocabulario abierto sale de
**embeddings de texto calculados una sola vez y guardados**: el modelo de texto nunca corre en la
app. El VLM queda, si hace falta, **solo como "profesor" offline** para etiquetar fotos de
entrenamiento (destilación).

| Pieza | v1 (hoy) | v2 liviana |
|---|---|---|
| Qué hay | Modelo A: cabeza lineal de 96 clases | **cabeza "por nombre"**: las features de la foto se comparan con los vectores de texto guardados de cada comida |
| Cuántos gramos | Modelo B: una query aprendida por clase | **Modelo B con queries de texto** (los mismos vectores guardados) |
| Redes en la app | dos backbones (A y features cacheadas para B) | **una sola**, compartida: ya medimos que rinde igual (§3.4, `pred_q_own`) |
| Escala | cámara fija a 36 cm | protocolo de foto + plato o cubierto como referencia (a estudiar) |
| Nutrientes | tabla de Nutrition5k | ARGENFOODS / SARA2, con USDA FDC de respaldo |
| Agregar una comida | reentrenar | **agregar su nombre a la lista**; mejora con unos pocos ejemplos |

## 3. Arquitectura

```
                          (offline, una vez)
lista de comidas ──► SigLIP 2 texto ──► tabla de vectores T  (N comidas × 768, unos MB)

                          (en la app, por foto)
foto ──► ConvNeXt-T ──► tokens de imagen (10×14) ──┬─► pooling ─► proyección ─► similitud con T
                                                   │                           ─► comidas presentes
                                                   │                              (el usuario confirma)
                                                   └─► Modelo B: query = proyección(T[comida])
                                                        cross-attention a los tokens
                                                        ─► gramos por comida (+ intervalo)
gramos × nutrientes/g (tabla) ─► kcal y macros
```

### Cambios de código respecto del v1
1. **Modelo B:** `nn.Embedding(n_clases)` → `Linear(vector_de_texto)`. HIDDEN sigue siendo una query
   aprendida aparte. En Nutrition5k se puede entrenar con los ingredientes por nombre (169 con ≥ 5
   platos en train), no con 95 clases + `other`.
2. **Reconocimiento:** la capa lineal de 96 salidas se reemplaza por proyección + similitud
   (escalada) contra T. Se entrena con la misma BCE. Una clase nueva = una fila nueva en T.
3. **Una red:** el backbone se comparte; la pérdida es la del modelo de punta a punta con
   `aux` > 0 (ya implementado en `train_e2e_model_b.py`).
4. **Incertidumbre (después):** media y dispersión de gramos (Gaussian NLL o cuantiles).

### Qué se reutiliza
Prácticamente todo: datos, splits agrupados, métricas, bootstrap, `PortionModel`,
`portion_loss`, `fit`, el entrenamiento de punta a punta y Optuna. Depth Anything se deja de lado:
no aportó (§3.4) y suma un modelo más en la app.

### Lo que mostró la demo de embeddings (scratch, 2026-12-18)
SigLIP 2 entiende comida argentina y en castellano: milanesa ↔ schnitzel 0,92, puré de papa ↔
mashed potatoes 0,92, ñoquis ↔ gnocchi 0,95. Pero todo lo que es comida queda "cerca"
(0,76–0,92), y entre los 169 ingredientes que Nutrition5k realmente enseña, las preparaciones
argentinas no tienen buenos vecinos (empanada → steak/pizza; tarta de verdura → pizza/tortilla).
**El nombre no es el problema; lo que falta son datos de preparaciones con peso.**

## 4. Datos: qué se suma y cuándo

| Para qué | Fuente | Licencia | Cuándo |
|---|---|---|---|
| Gramos | **Nutrition5k** (ya está) | CC BY 4.0 | pasos 1–2 |
| Gramos de preparaciones | **Intake24**, fotos de porciones (series "as served" con peso; repositorio enlazado en su página de recursos) | Open Government Licence (confirmar el LICENSE del repo de imágenes) | paso 3 |
| Gramos de preparaciones | ASA24 (>17k imágenes) | "freely available"; confirmar términos | paso 3, si Intake24 no alcanza |
| Gramos argentinos | **Smart24Food** (CC BY 4.0, sin productos de marca) | ✅ | paso 3, junto con Intake24 |
| Gramos, solo para la materia | Food Portion Benchmark, NutritionVerse-Real | NC | comparaciones, entrenamientos separados |
| Reconocer comida argentina (solo etiquetas) | fotos propias, Open Images (CC BY, verificar foto por foto), etiquetadas por un VLM offline | depende de la fuente | paso 4 |
| Nutrientes | ARGENFOODS / SARA2, USDA FDC | ⚠️ / CC0 | paso 4 |

**Splits sin fuga en las series de porciones:** la misma comida aparece en varios pesos, así que
hay que separar **por alimento o serie**, nunca por foto.

## 5. Próximos pasos

| Paso | Qué | Datos nuevos | Máquina | Qué responde |
|---|---|---|---|---|
| **1** | Modelo B con queries de texto + **ingredientes escondidos** | ninguno | ~1–2 h | ¿el nombre alcanza para pesar comida no vista? |
| **2** | Red única: reconocimiento "por nombre" + gramos | ninguno | ~2–3 h | ¿una red liviana con vocabulario abierto rinde como el v1? ¿reconoce algo de lo escondido (zero-shot)? |
| **3** | Sumar Intake24 | descarga + inspección | ~2–4 h | ¿sumar preparaciones de otra fuente mejora lo no visto? |
| **4** | Comida argentina | fotos propias chicas (20–50 platos pesados) + etiquetas | — | ¿cuánto se cae fuera de Nutrition5k? |
| aparte | Cierre del v1: evaluar test una sola vez | — | minutos | número final para el informe de la materia |

Cada paso se decide con el resultado del anterior; nada se lanza sin entender qué mide.

## 6. Producto (si algún día)
- **Inferencia:** una ConvNeXt-T exportada (ONNX / Core ML / TFLite) corre en el celular. Sin
  servidor, sin costo por foto, y la foto no sale del teléfono (privacidad).
- **Backbone:** DINOv3 permite uso comercial pero con licencia propia (revisión legal).
  Alternativas Apache: DINOv2, o el encoder de imagen de SigLIP 2.
- **Regulación:** si se promociona para diabetes (dosis de insulina), puede entrar en software
  médico (ANMAT). Como herramienta de bienestar general es más simple.

## Fuentes
- Licencias de datos: [Nutrition5k (paper)](https://arxiv.org/abs/2103.03375) ·
  [Intake24, recursos abiertos](https://intake24.com/resources) · [Intake24, imágenes de porciones (CLI)](https://docs.intake24.org/cli/find-portion-images) · [Open Images](https://research.google/blog/open-images-v7-now-featuring-point-labels/) ·
  [ASA24, imágenes de porciones](https://epi.grants.cancer.gov/asa24/resources/portionsize.html) ·
  [Smart24Food Atlas](https://pmc.ncbi.nlm.nih.gov/articles/PMC13614558/) y
  [registro en Zenodo](https://zenodo.org/records/22134022) ·
  [Food Portion Benchmark](https://huggingface.co/datasets/issai/Food_Portion_Benchmark) ·
  [NutritionVerse-Real](https://www.kaggle.com/datasets/nutritionverse/nutritionverse-real) ·
  [NutritionVerse-3D](https://www.kaggle.com/datasets/amytai/nutritionverse-3d) ·
  [NutritionVerse-Synth](https://arxiv.org/abs/2312.06192) ·
  [MetaFood3D](https://lorenz.ecn.purdue.edu/~food3d/) ·
  [MM-Food-100K](https://huggingface.co/datasets/Codatta/MM-Food-100K) ·
  [USDA FoodData Central](https://fdc.nal.usda.gov/) ·
  [ARGENFOODS (UNLu)](https://www.argenfood.unlu.edu.ar/)
- Licencias de modelos: [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license) ·
  [Depth Anything V2 Metric Indoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) ·
  [licencias de modelos abiertos comparadas](https://aiusecases.dev/guides/open-model-licences-for-commercial-use/)
- VLM y porciones: [benchmark de VLM abiertos, 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13764829) ·
  [ChatGPT, Claude y Gemini estimando nutrientes, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12513282)
