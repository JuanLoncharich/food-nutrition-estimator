# Set propio: fotos pesadas en balanza

Para saber cuánto le erra el modelo **en fotos reales tuyas**, no en las de estudio del atlas.
Con 20–50 platos ya se ve si sirve; el script compara contra "porción típica" (lo que adivinarías
sin mirar la foto), que es el piso que el modelo tiene que superar.

## Qué hacer en cada comida

1. **Pesar cada cosa por separado**, en gramos, con balanza de cocina:
   plato vacío en la balanza → tara → servís la primera comida → anotás → tara → la segunda → …
   Si algo viene mezclado (guiso, ensalada de varias cosas, fideos con salsa), pesalo como una sola
   comida con un nombre que lo describa ("guiso de lentejas", "fideos con tuco").
2. **Sacar 2 fotos antes de comer**, en **horizontal** (el modelo recorta la foto al centro en 4:3
   apaisado: una foto vertical pierde arriba y abajo del plato):
   - `arriba`: desde arriba, plato entero en cuadro.
   - `45`: a unos 45°, como en las fotos del atlas.
   Con el plato entero y algo de mesa alrededor (los cubiertos al lado ayudan: dan escala).
3. **Anotar** en `data/own/pesadas.csv` (una fila por comida pesada):

```csv
plato,comida,gramos,notas
p001,milanesa de carne,182,frita
p001,puré de papa,240,
p001,ensalada de tomate,95,con aceite
p002,fideos con tuco,310,
```

4. Guardar las fotos en `data/own/fotos/` con el número de plato adelante:
   `p001_arriba.jpg`, `p001_45.jpg`, `p002_arriba.jpg`, …

Las fotos y los resultados quedan en `data/own/`, que **no se sube a git** (son tuyas).

## Correr la evaluación

```bash
uv run scripts/eval_own_photos.py
```

Escribe `data/own/resultados.md` (resumen) y `resultados.csv` (cada comida en cada foto):
error en gramos por comida, error del total visible del plato (gramos y kcal), cuántas caen dentro
de ±25%, sesgo, comparación con la porción típica, por tipo de foto (`arriba` vs `45`) y las 10 peores.

## Detalles que importan

- **JPG o PNG.** Si el celular guarda HEIC (iPhone), cambiarlo a "Más compatible" en Ajustes → Cámara → Formatos.
- La rotación del celular (EXIF) se aplica sola.
- Lo invisible (aceite, sal, manteca) no se puede pesar en el plato: el modelo lo estima aparte y
  **no entra** en la comparación. Si querés, anotá en `notas` cuánto aceite usaste.
- Una estimación a ojo (tuya o de una IA) **no reemplaza la balanza**: compararía al modelo con otra
  estimación con su propio error de ~20–40%, y no se sabría cuál de los dos le erra.
