"""Local web app for the photo tool (Gradio): photo -> foods -> grams, kcal and macros.

    uv run scripts/app.py            # http://127.0.0.1:7860, only this computer
    uv run scripts/app.py --lan      # also from the phone, on the same network (anyone on it can enter)

Same pipeline as scripts/predict_photo.py (food_nutrition.infer); the logic lives in food_nutrition.ui.
The model is loaded once, at start (GPU if there is one). Nothing leaves the computer (share=False).
"""

import argparse
import socket
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd

from food_nutrition.infer import Estimator, open_photo, to_json
from food_nutrition.model_a.data import crop_resize_4x3
from food_nutrition.model_b.text_queries import encode
from food_nutrition.ui import (AUTO, TAGS, all_weighed, is_portrait, notes_for, pick_choices, results, save_plate,
                               spec_from_row)

MAX_ROWS, START_ROWS = 8, 3
FIELDS = 9  # per row: name, count, grams, pick, kcal, fat, carb, prot, unit_g
OUT = Path(tempfile.mkdtemp(prefix="estimador_"))

HOWTO = """
**Cómo sacar la foto**
- **Horizontal** (el modelo recorta al centro en 4:3 apaisado).
- El **plato entero** ocupando **1/2 a 2/3 del cuadro**, centrado.
- **Desde arriba o a 45°.**
- **Cubiertos** o algo de tamaño conocido al lado (da la escala).
- **Buena luz pareja**, sin sombras fuertes ni contraluz.
- **Un plato por foto**, nada encima de la comida, y **antes de comer**.

**Para mejores números:** dar la **cantidad** en lo contable (huevos, tostadas, empanadas) y, si se puede, **pesar**.
"""

PORTRAIT = ("⚠️ **La foto es vertical.** El modelo la recorta al centro en 4:3 apaisado, así que pierde "
            "**arriba y abajo** del plato (mirá el recorte). Conviene sacarla **horizontal**.")


def build(est: Estimator, own: Path = Path("data/own")) -> gr.Blocks:
    lookup = est.lookup
    _, all_choices = pick_choices(lookup, "")

    def specs_from(values) -> list:
        rows = [values[i:i + FIELDS] for i in range(0, len(values), FIELDS)]
        return [s for s in (spec_from_row(*r) for r in rows) if s is not None]

    def on_photo(path):
        if not path:
            return None, ""
        photo = open_photo(path)
        return crop_resize_4x3(photo), PORTRAIT if is_portrait(photo) else ""

    def on_name(name, current):
        best, choices = pick_choices(lookup, name)
        value = current if current and current != AUTO and current in choices else AUTO
        info = f"Mejores: {' · '.join(best)}" if best else "Elegí de la tabla o escribí para buscar"
        return gr.Dropdown(choices=choices, value=value, info=info)

    def on_suggest(path, *names):
        if not path:
            raise gr.Error("Primero subí una foto.")
        sug = est.suggest(open_photo(path), 8)
        table = sug.assign(similarity=sug.similarity.round(3)).rename(
            columns={"name": "comida", "source": "fuente", "similarity": "similitud"})
        fill = list(names)
        if not any((n or "").strip() for n in names):  # only into an empty list
            fill[:3] = sug.name.head(3).tolist()
        msg = ("⚠️ **Sugerencias zero-shot** (SigLIP 2 sin entrenar para esto): **poco confiables**. "
               "Revisá los nombres y corregilos antes de estimar." +
               (" Se cargaron las 3 primeras en la lista." if fill != list(names) else ""))
        return [gr.Dataframe(value=table, visible=True), msg, *[gr.Textbox(value=n) for n in fill], *[on_name(n, AUTO) for n in fill]]

    def on_estimate(path, *values):
        if not path:
            raise gr.Error("Primero subí una foto.")
        specs = specs_from(values)
        if not specs:
            raise gr.Error("Escribí al menos una comida (o usá «Sugerir comidas»).")
        items, hidden = est.grams(open_photo(path), specs)
        df = results(specs, items, hidden, est.hidden_per_g)
        out = OUT / f"{Path(path).stem}_estimacion.json"
        out.write_text(to_json(items, hidden, est.hidden_per_g))
        can_save = all_weighed(specs)
        note = ("Todas las comidas tienen gramos pesados: podés guardar el plato en el set propio." if can_save else
                "Para guardar en el set propio, cargá los gramos pesados de **todas** las comidas.")
        return df, gr.DownloadButton(value=str(out), visible=True), gr.Button(interactive=can_save), note

    def on_save(path, tag, saved, *values):
        if not path:
            raise gr.Error("Primero subí una foto.")
        specs = specs_from(values)
        if not all_weighed(specs):
            raise gr.Error("Faltan gramos pesados en alguna comida.")
        key = (str(Path(path).resolve()), tuple((s.name, s.grams) for s in specs), tag)
        if key in saved:
            raise gr.Error("Esta foto con estas comidas ya se guardó.")
        plate, dest = save_plate(path, specs, tag, own, [notes_for(s) for s in specs])
        return (f"✅ Guardado como **{plate}**: `{dest}` y {len(specs)} filas en `{own / 'pesadas.csv'}`.",
                saved | {key})

    with gr.Blocks(title="Estimador de comida", analytics_enabled=False) as demo:
        gr.Markdown("# Estimador de comida por foto\nGramos, kcal y macros de un plato. Todo corre en esta computadora.")
        with gr.Row():
            photo = gr.Image(label="Foto (subila o sacala con la cámara)", type="filepath",
                             sources=["upload", "webcam", "clipboard"], height=360)
            crop = gr.Image(label="Lo que ve el modelo (recorte 4:3 apaisado)", interactive=False, height=360)
        portrait = gr.Markdown()
        with gr.Accordion("Cómo sacar la foto", open=False):
            gr.Markdown(HOWTO)

        gr.Markdown("## Comidas del plato\nUna fila por comida. Todo lo demás es opcional: **cantidad** "
                    "(usa el peso por unidad de la tabla), **gramos pesados** (pisan al modelo), otra **comida de la "
                    "tabla** para los nutrientes, o **tus nutrientes** por 100 g. Un 0 cuenta como «no lo sé».")
        with gr.Row():
            suggest_btn = gr.Button("Sugerir comidas")
            add_btn = gr.Button("+ Agregar comida")
        suggest_msg = gr.Markdown()
        suggest_table = gr.Dataframe(label="Sugerencias", interactive=False, visible=False)

        rows, names, picks, fields = [], [], [], []
        for i in range(MAX_ROWS):
            with gr.Group(visible=i < START_ROWS) as row:
                with gr.Row():
                    name = gr.Textbox(label=f"Comida {i + 1}", placeholder="ej.: huevos fritos", max_lines=1, scale=3)
                    count = gr.Number(None, label="Cantidad", minimum=0, scale=1)
                    grams = gr.Number(None, label="Gramos pesados", minimum=0, scale=1)
                    pick = gr.Dropdown(choices=all_choices, value=AUTO, label="Comida de la tabla (nutrientes)",
                                       allow_custom_value=True, filterable=True, scale=4)
                with gr.Accordion("Nutrientes propios (por 100 g, de la etiqueta o tu receta)", open=False):
                    with gr.Row():
                        mine = [gr.Number(None, label=t, minimum=0) for t in
                               ("kcal", "Grasa (g)", "Carbohidratos (g)", "Proteína (g)", "Peso por unidad (g)")]
            rows.append(row)
            names.append(name)
            picks.append(pick)
            fields += [name, count, grams, pick, *mine]
            for ev in (name.blur, name.submit):
                ev(on_name, [name, pick], pick)

        n_rows = gr.State(START_ROWS)

        def on_add(n):
            n = min(n + 1, MAX_ROWS)
            return [n, *[gr.Group(visible=i < n) for i in range(MAX_ROWS)]]

        add_btn.click(on_add, n_rows, [n_rows, *rows])

        estimate_btn = gr.Button("Estimar", variant="primary")
        gr.Markdown("## Resultado")
        table = gr.Dataframe(interactive=False, wrap=True)
        json_btn = gr.DownloadButton("Descargar JSON", visible=False)
        save_note = gr.Markdown()
        with gr.Row():
            tag = gr.Radio(list(TAGS), value="arriba", label="Tipo de foto (para el set propio)")
            save_btn = gr.Button("Guardar en el set propio", interactive=False)
        save_msg = gr.Markdown()
        saved = gr.State(frozenset())

        photo.change(on_photo, photo, [crop, portrait])
        suggest_btn.click(on_suggest, [photo, *names], [suggest_table, suggest_msg, *names, *picks])
        estimate_btn.click(on_estimate, [photo, *fields], [table, json_btn, save_btn, save_note])
        save_btn.click(on_save, [photo, tag, saved, *fields], [save_msg, saved])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lan", action="store_true", help="listen on the local network (to use it from the phone)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--own", type=Path, default=Path("data/own"), help="own set folder (docs/SET_PROPIO.md)")
    args = ap.parse_args()

    print("Cargando el modelo (una sola vez)...", flush=True)
    est = Estimator()
    encode(["warm-up"])  # loads SigLIP 2 for the name search now, not on the first request
    print(f"Modelo y búsqueda en: {est.device}", flush=True)
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    if args.lan:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("10.255.255.255", 1))  # UDP connect sends nothing: it only picks the LAN interface
                ip = s.getsockname()[0]
        except OSError:
            ip = "<la IP de esta computadora>"
        print(f"\n⚠️  ATENCIÓN: escuchando en la red local. CUALQUIERA en esta red puede entrar en "
              f"http://{ip}:{args.port} y ver/subir fotos y guardar en {args.own}/.\n"
              "   (La cámara en vivo del navegador del celular pide HTTPS: usá «subir» y elegí la cámara.)\n", flush=True)
    build(est, args.own).queue(default_concurrency_limit=1).launch(server_name=host, server_port=args.port, share=False)


if __name__ == "__main__":
    main()
