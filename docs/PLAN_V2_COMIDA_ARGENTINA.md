# Plan v2: comida argentina, licencias y arquitectura

Escrito el 2026-12-18. Contexto: el sistema v1 (Modelo A de 95 clases + Modelo B) funciona sobre
Nutrition5k, una cafetería de California. Para usarlo con comida argentina (milanesas, guiso,
empanadas) hace falta reconocer comida fuera de esas 95 clases y estimar sus gramos. Este
documento filtra datos y modelos por licencia (para la materia y para un eventual producto) y
propone cómo adaptar lo que ya tenemos.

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
| **Smart24Food Atlas** | 3.273 fotos de 998 alimentos argentinos, porciones pesadas, 45° con tenedor y cuchillo | fotos: ❓ (el paper es CC BY; las imágenes no se pueden descargar) | ❓ pedir | ❓ pedir o colaborar |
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

## 2. Qué cambia respecto del v1

| Pieza | v1 (hoy) | v2 |
|---|---|---|
| Qué hay | Modelo A: 95 clases fijas | **VLM** (Qwen3-VL o API) con vocabulario abierto, anclado a la tabla de composición |
| Dónde está | implícito en la atención | **máscara por comida** (SAM 2, con la caja que da el VLM) |
| Cuántos gramos | Modelo B: una query aprendida por clase | **Modelo B con queries de texto**: embedding del nombre (SigLIP 2) + la máscara, así sirve para comida nueva |
| Escala | cámara fija a 36 cm (Nutrition5k) | **objeto de referencia** en la foto (plato estándar, tenedor, tarjeta) o profundidad del celular si tiene LiDAR; protocolo fijo como respaldo |
| Nutrientes | tabla de Nutrition5k | ARGENFOODS / SARA2, con USDA FDC de respaldo |

## 3. Arquitectura v2

```
foto ──► VLM (Qwen3-VL) ──► lista de comidas + caja de cada una
              │                     │
              │            elegir la entrada de la tabla (recuperación por texto:
              │            top-k por embeddings, el VLM elige) ← el usuario puede corregir
              ▼                     ▼
        SAM 2 (caja → máscara)     embedding de texto del nombre (SigLIP 2)
              │                     │
              ▼                     ▼
   backbone (DINOv2/DINOv3) ─► Modelo B v2: query = texto + máscara
                                  cross-attention a los tokens de imagen
                                  → gramos por comida (+ incertidumbre)
                                            │
                                            ▼
                         gramos × nutrientes/g (tabla) → kcal y macros
```

### Modelo B v2: qué se cambia del actual
1. **Query:** `nn.Embedding(n_clases)` pasa a `Linear(embedding_de_texto)`. Ventaja inmediata:
   en Nutrition5k se puede entrenar con los **555 ingredientes** por nombre, no con 95 clases +
   `other`.
2. **Máscara:** cada query se suma con la máscara de su comida resumida en la grilla de tokens
   (o se usa como sesgo de atención), así "sabe dónde mirar".
3. **Salida con incertidumbre:** media y dispersión (pérdida tipo Gaussian NLL o cuantiles), para
   decir "150–190 g" y no un número suelto.
4. **Opcional, para generalizar a comida nueva:** cabeza "física": gramos = área real × altura
   media × densidad aparente. El área sale de la máscara y la escala, y la altura la predice la
   red. Pide densidades aparentes por alimento (existe la FAO/INFOODS Density Database; la
   licencia no está verificada).

### Qué se reutiliza del repo
- **Todo el andamiaje:** descarga, tablas validadas, splits agrupados (la lección de la fuga),
  métricas, bootstrap por plato, bitácora.
- `PortionModel`, `portion_loss` (ponderación gramos/kcal), `fit`, el entrenamiento de punta a
  punta y Optuna: se adaptan las queries, no se reescribe.
- **El protocolo de evaluación** "ingredientes reales vs predichos" pasa a ser "con corrección
  del usuario vs automático", la métrica natural del producto.
- **Modelo A (95 clases):** queda como baseline rápido y para el benchmark de Nutrition5k. En v2
  lo reemplaza el VLM.
- **Depth Anything:** se deja de lado (no aportó). La escala se resuelve con referencia.

**Conclusión: no se tira nada. Se cambia la entrada del Modelo B y se agrega el VLM adelante.**

## 4. Entrenamiento

| Etapa | Datos | Qué se entrena | Qué se mide |
|---|---|---|---|
| 0. Baselines | 20–50 platos propios pesados | nada | VLM zero-shot (Claude/GPT/Qwen3-VL pidiendo gramos) vs balanza; v1 en lo que cubre |
| 1. Queries de texto | Nutrition5k (555 ingredientes) | Modelo B v2 sobre features congeladas, después de punta a punta | igual que v1 en val; **y un split de ingredientes no vistos** (se sacan ingredientes enteros de train) para medir si generaliza a comida nueva |
| 2. Multi-dominio | + Intake24 + ASA24 (+ FPB y NutritionVerse solo en la versión de la materia) | mismo modelo; una "fuente" como token | error por fuente; cuánto ayuda sumar datos |
| 3. Pipeline completo | VLM + SAM 2 + Modelo B v2 | nada nuevo (o LoRA al VLM si reconoce mal) | platos propios: automático vs con corrección |
| 4. Argentina | Smart24Food (si se consigue) + platos propios | ajuste fino | error en comida argentina |

**Splits sin fuga:** en las series de porciones (Intake24, ASA24, Smart24Food) la misma comida
aparece en varios pesos. Hay que separar **por alimento o serie**, nunca por imagen; si no, se
repite el problema de Nutrition5k.

**Alternativa a comparar:** ajustar el VLM directamente (Qwen3-VL-8B con QLoRA entra en 16 GB)
para que devuelva comidas + gramos. Es la otra arquitectura posible; vale como baseline fuerte
contra el sistema modular.

## 5. Lo que no se puede evitar
- **Un set de prueba propio** (50–100 platos argentinos pesados por ingrediente). Sin eso no hay
  forma honesta de afirmar que funciona con comida argentina real. Es mucho menos trabajo que un
  set de entrenamiento.
- **Pedir permisos:** Smart24Food (fabio.pacheco@uap.edu.ar), MetaFood3D (Purdue), términos de
  ASA24 (NCI) y de ARGENFOODS (UNLu).

## 6. Producto (si algún día)
- **Costo por foto:** VLM por API ~centavos de dólar; Qwen3-VL local pide un servidor con GPU.
  En el celular hoy no entra un VLM bueno: el modelo de gramos sí (ConvNeXt-T es chico).
- **Privacidad:** las fotos de comida son datos de salud. Si van a una API de terceros, decirlo y
  pedir consentimiento.
- **Regulación:** si se promociona para diabetes (conteo de carbohidratos para dosificar
  insulina), puede entrar en software médico (ANMAT). Como herramienta de bienestar general es
  más simple.

## Fuentes
- Licencias de datos: [Nutrition5k (paper)](https://arxiv.org/abs/2103.03375) ·
  [Intake24, recursos abiertos](https://intake24.com/resources) ·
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
