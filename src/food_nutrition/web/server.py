"""The photo app's server: a small JSON API over `infer.Estimator` plus the static page in this folder.

    uv run scripts/app.py            # http://127.0.0.1:7860

Endpoints (all local; nothing leaves the computer):
    POST /api/photo      upload a photo -> id, upright preview, whether it is portrait, the model's 4:3 crop box
    GET  /api/foods      ?q=name&k=n: table foods for a name (nutrients per 100 g, grams of one unit)
    POST /api/suggest    zero-shot food names for the photo
    POST /api/estimate   foods (with the user's corrections) -> grams, kcal and macros per food and in total
    POST /api/save       a weighed plate into the own set (docs/SET_PROPIO.md)
    GET/POST/DELETE /api/plates   the user's plates (name, real diameter), kept in <own>/platos.json
    GET  /api/config     the model's input size and the atlas scale (pixels per cm), for the page's crop box
The model runs one request at a time (one GPU); the page and the photo store live in this process.
"""

from __future__ import annotations

import io
import json
import tempfile
import threading
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from food_nutrition.infer import NUTR, Estimator, open_photo, to_json
from food_nutrition.model_a.data import IMG_HW
from food_nutrition.scale import PX_PER_CM
from food_nutrition.scale import Plate as PlateGeometry
from food_nutrition.ui import TAGS, all_weighed, grams_source, is_portrait, notes_for, save_plate, spec_from_row

HERE = Path(__file__).parent
SOURCES = {"atlas": "Smart24Food", "nutrition5k": "Nutrition5k", "your values": "Tus valores"}
KCAL_PER_G = {"carb_g": 4, "protein_g": 4, "fat_g": 9}


class Food(BaseModel):
    name: str
    count: float | None = None
    grams: float | None = None
    pick: str | None = None  # a table food for the nutrients; None = the best match
    kcal: float | None = None  # own nutrients per 100 g
    fat: float | None = None
    carb: float | None = None
    prot: float | None = None
    unit: float | None = None  # own grams of one unit


class PlateMark(BaseModel):
    """Where the plate is, as fractions of the upright photo (centre and horizontal width), and its size."""
    cx: float
    cy: float
    w: float
    cm: float


class Plate(BaseModel):
    photo: str
    foods: list[Food]
    tag: str | None = None
    plate: PlateMark | None = None


class MyPlate(BaseModel):
    name: str
    cm: float
    kind: str = "playo"  # playo | hondo | bowl


def crop_box(w: int, h: int) -> dict:
    """The part of a w x h photo that `crop_resize_4x3` keeps, as fractions of the photo."""
    target = IMG_HW[1] / IMG_HW[0]
    if w / h > target:
        cw = h * target
        return {"x": (w - cw) / 2 / w, "y": 0.0, "w": cw / w, "h": 1.0}
    ch = w / target
    return {"x": 0.0, "y": (h - ch) / 2 / h, "w": 1.0, "h": ch / h}


def split_source(s: str) -> tuple[str, str]:
    """'Huevo frito con sal (atlas)' -> ('Huevo frito con sal', 'Smart24Food')."""
    if s == "your values":
        return "Tus valores", SOURCES[s]
    food, _, src = s.rpartition(" (")
    return food, SOURCES.get(src.rstrip(")"), src.rstrip(")"))


def table_row(r) -> dict:
    unit = getattr(r, "unit_g", np.nan)
    return {"food": r.food, "source": SOURCES.get(r.source, r.source), "kcal_100g": round(float(r.kcal) * 100),
            "unit_g": None if unit != unit else float(unit)}


def macros(per_food: list[dict]) -> dict:
    tot = {k: sum(f[k] for f in per_food) for k in ("grams", "kcal", "fat_g", "carb_g", "protein_g")}
    kcal_macros = sum(tot[k] * v for k, v in KCAL_PER_G.items()) or 1
    tot["share"] = {k: tot[k] * v / kcal_macros for k, v in KCAL_PER_G.items()}  # share of macro kcal
    return tot


def create_app(est: Estimator, own: Path = Path("data/own")) -> FastAPI:
    app = FastAPI(title="Estimador", docs_url=None, redoc_url=None)
    store = Path(tempfile.mkdtemp(prefix="estimador_"))
    photos: dict[str, Path] = {}
    sizes: dict[str, tuple[int, int]] = {}  # upright size of each photo
    plates_file = own / "platos.json"

    def my_plates() -> list[dict]:
        return json.loads(plates_file.read_text()) if plates_file.exists() else []

    def geometry(plate: Plate) -> PlateGeometry | None:
        m = plate.plate
        if m is None:
            return None
        if not (0 < m.w <= 3 and 5 <= m.cm <= 60):
            raise HTTPException(400, "El plato tiene que medir entre 5 y 60 cm, y estar marcado sobre la foto.")
        w, h = sizes[plate.photo]
        return PlateGeometry(m.cx * w, m.cy * h, m.w * w, m.cm)
    lock = threading.Lock()  # one model call at a time
    saved: set = set()

    def photo_path(pid: str) -> Path:
        if pid not in photos:
            raise HTTPException(404, "La foto ya no está: volvé a subirla.")
        return photos[pid]

    @app.post("/api/photo")
    def upload(file: UploadFile = File(...)):
        data = file.file.read()
        try:
            im = open_photo(io.BytesIO(data))
            im.load()
        except Exception:
            raise HTTPException(400, "No pude abrir ese archivo como foto. Probá con un JPG o PNG.")
        pid = uuid.uuid4().hex[:12]
        ext = (im.format or "jpeg").lower().replace("jpeg", "jpg")
        path = store / f"{pid}.{ext}"
        path.write_bytes(data)
        preview = im.convert("RGB")
        preview.thumbnail((1600, 1600))
        preview.save(store / f"{pid}_preview.jpg", quality=88)
        photos[pid] = path
        sizes[pid] = im.size
        return {"id": pid, "url": f"/api/photo/{pid}", "width": im.width, "height": im.height,
                "portrait": is_portrait(im), "crop": crop_box(im.width, im.height)}

    @app.get("/api/photo/{pid}")
    def preview(pid: str):
        photo_path(pid)
        return FileResponse(store / f"{pid}_preview.jpg", media_type="image/jpeg")

    @app.get("/api/foods")
    def foods(q: str = "", k: int = 3):
        if not q.strip():
            return []
        return [table_row(r) for r in est.lookup.match(q, max(1, min(k, 30))).itertuples()]

    @app.post("/api/suggest")
    def suggest(plate: Plate):
        with lock:
            sug = est.suggest(open_photo(photo_path(plate.photo)), 8)
        return [{"name": r.name, "source": SOURCES.get(r.source, r.source)} for r in sug.itertuples()]

    def specs_of(plate: Plate):
        specs = [spec_from_row(f.name, f.count, f.grams, f.pick, f.kcal, f.fat, f.carb, f.prot, f.unit)
                 for f in plate.foods]
        specs = [s for s in specs if s is not None]
        if not specs:
            raise HTTPException(400, "Escribí al menos un alimento.")
        return specs

    @app.post("/api/estimate")
    def estimate(plate: Plate):
        specs = specs_of(plate)
        with lock:
            items, hidden = est.grams(open_photo(photo_path(plate.photo)), specs, geometry(plate))
        per_food = []
        for sp, it in zip(specs, items):
            t = it.totals()
            food, source = split_source(it.nutrients_from)
            per_food.append({"name": it.query, "grams": it.grams, "how": grams_source(sp, it),
                             "model_grams": None if it.model_grams != it.model_grams else it.model_grams,
                             "count": sp.count, "weighed": sp.grams is not None,
                             **dict(zip(NUTR, map(float, t))), "table_food": food, "source": source,
                             "alternatives": [dict(zip(("food", "source"), split_source(a))) for a in it.alternatives]})
        h = hidden * est.hidden_per_g
        invisible = {"name": "Lo que no se ve (aceite, sal)", "grams": hidden, "kcal": float(h[0]), "fat_g": float(h[1]),
                     "carb_g": float(h[2]), "protein_g": float(h[3])}
        return {"foods": per_food, "invisible": invisible, "total": macros([*per_food, invisible]),
                "can_save": all_weighed(specs), "json": to_json(items, hidden, est.hidden_per_g)}

    @app.post("/api/save")
    def save(plate: Plate):
        if plate.tag not in TAGS:
            raise HTTPException(400, "Elegí si la foto es desde arriba o a 45°.")
        specs = specs_of(plate)
        if not all_weighed(specs):
            raise HTTPException(400, "Para guardar, cada alimento tiene que tener sus gramos pesados.")
        key = (plate.photo, tuple((s.name, s.grams) for s in specs), plate.tag)
        if key in saved:
            raise HTTPException(409, "Este plato ya está guardado.")
        notes = [notes_for(s) for s in specs]
        if (g := geometry(plate)) is not None:  # keep the plate for later evaluation and training
            mark = f"plato={g.cm:g}cm@{plate.plate.cx:.3f},{plate.plate.cy:.3f},{plate.plate.w:.3f}"
            notes = [f"{n}; {mark}" if n else mark for n in notes]
        plate_id, dest = save_plate(photo_path(plate.photo), specs, plate.tag, own, notes)
        saved.add(key)
        return {"plate": plate_id, "photo": str(dest), "rows": len(specs)}

    @app.get("/api/config")
    def config():
        return {"model_w": IMG_HW[1], "model_h": IMG_HW[0], "px_per_cm": PX_PER_CM}

    @app.get("/api/plates")
    def plates():
        return my_plates()

    @app.post("/api/plates")
    def add_plate(p: MyPlate):
        name = p.name.strip()
        if not name or not 5 <= p.cm <= 60:
            raise HTTPException(400, "Poné un nombre y un diámetro entre 5 y 60 cm.")
        rows = my_plates()
        new = {"id": uuid.uuid4().hex[:8], "name": name, "cm": round(p.cm, 1),
               "kind": p.kind if p.kind in ("playo", "hondo", "bowl") else "playo"}
        plates_file.parent.mkdir(parents=True, exist_ok=True)
        plates_file.write_text(json.dumps([*rows, new], ensure_ascii=False, indent=1))
        return new

    @app.delete("/api/plates/{plate_id}")
    def delete_plate(plate_id: str):
        rows = my_plates()
        plates_file.write_text(json.dumps([r for r in rows if r["id"] != plate_id], ensure_ascii=False, indent=1))
        return {"ok": True}

    app.mount("/", StaticFiles(directory=HERE / "static", html=True), name="static")
    return app
