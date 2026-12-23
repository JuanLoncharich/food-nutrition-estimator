"""The photo app's logic (food_nutrition.ui and the server's helpers), without models."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from food_nutrition.infer import FoodSpec, Item
from food_nutrition.ui import (AUTO, all_weighed, grams_source, is_portrait, next_plate_id, notes_for, save_plate,
                               spec_from_row)
from food_nutrition.web.server import crop_box, macros, split_source


def test_spec_from_row_empty_and_plain():
    assert spec_from_row("") is None and spec_from_row("   ", 3) is None
    s = spec_from_row(" huevos fritos ", None, "", AUTO)
    assert s == FoodSpec("huevos fritos")


def test_spec_from_row_corrections():
    s = spec_from_row("huevos fritos", 3, None, "Huevo de gallina, entero, frito")
    assert s.count == 3 and s.grams is None and s.pick == "Huevo de gallina, entero, frito"
    assert spec_from_row("arroz", None, "150,5").grams == 150.5
    assert spec_from_row("arroz", 0, -1).count is None  # not positive -> not given
    s = spec_from_row("brownie proteico", 1, None, None, 350, None, "30", 25, 60)
    assert np.allclose(s.per_100g, [350, np.nan, 30, 25], equal_nan=True) and s.unit_g == 60
    assert spec_from_row("arroz", kcal=float("nan")).per_100g is None



def item(query, grams, grams_from, model_g, per_g=(2.0, 0.1, 0.2, 0.1)):
    return Item(query, grams, "X (atlas)", np.array(per_g), (), grams_from, model_g)


def test_grams_source_says_where_grams_come_from():
    specs = [FoodSpec("huevos", count=3), FoodSpec("pan", grams=50), FoodSpec("tomate"), FoodSpec("flan", count=1)]
    items = [item("huevos", 180, "3 x 60 g (99 by the model)", 99), item("pan", 50, "you (47 by the model)", 47),
             item("tomate", 80, "model", 80), item("flan", 120, "model (no unit weight: add [unidad=<g>])", 120)]
    how = [grams_source(s, i) for s, i in zip(specs, items)]
    assert how[:3] == ["cantidad × unidad (3 x 60 g)", "pesado", "modelo"]
    assert how[3].startswith("modelo (sin peso por unidad")


def test_server_helpers_crop_sources_and_macros():
    portrait = crop_box(300, 400)  # 3:4 -> keeps the middle 300 x 225
    assert portrait["x"] == 0 and portrait["w"] == 1 and abs(portrait["h"] - 225 / 400) < 1e-9
    assert abs(portrait["y"] - (400 - 225) / 2 / 400) < 1e-9
    wide = crop_box(1600, 900)  # 16:9 -> keeps the middle 1200 x 900
    assert wide["y"] == 0 and abs(wide["w"] - 0.75) < 1e-9 and abs(wide["x"] - 0.125) < 1e-9
    assert split_source("Huevo frito con sal (atlas)") == ("Huevo frito con sal", "Smart24Food")
    assert split_source("Pan (francés) (nutrition5k)") == ("Pan (francés)", "Nutrition5k")
    assert split_source("your values") == ("Tus valores", "Tus valores")
    t = macros([{"grams": 100, "kcal": 200, "fat_g": 10, "carb_g": 10, "protein_g": 5},
                {"grams": 50, "kcal": 100, "fat_g": 0, "carb_g": 10, "protein_g": 5}])
    assert t["grams"] == 150 and t["kcal"] == 300
    assert abs(sum(t["share"].values()) - 1) < 1e-9 and abs(t["share"]["fat_g"] - 90 / 210) < 1e-9


def test_portrait_and_all_weighed():
    assert is_portrait(Image.new("RGB", (30, 40))) and not is_portrait(Image.new("RGB", (40, 30)))
    assert not all_weighed([]) and not all_weighed([FoodSpec("a", grams=1), FoodSpec("b")])
    assert all_weighed([FoodSpec("a", grams=1)])
    assert notes_for(FoodSpec("a", count=2, pick="Pan")) == "cantidad=2; tabla=Pan"


def test_next_plate_id_looks_at_photos_and_csv(tmp_path):
    assert next_plate_id(tmp_path) == "p001"
    (tmp_path / "fotos").mkdir()
    (tmp_path / "fotos" / "p007_45.jpg").write_bytes(b"")
    assert next_plate_id(tmp_path) == "p008"
    (tmp_path / "pesadas.csv").write_text("plato,comida,gramos,notas\np012,arroz,100,\n")
    assert next_plate_id(tmp_path) == "p013"


def test_save_plate_appends_and_never_overwrites(tmp_path):
    photo = tmp_path / "in.png"
    Image.new("RGB", (64, 48), "red").save(photo)
    specs = [FoodSpec("milanesa, frita", grams=182), FoodSpec("puré", grams=240.5)]
    with pytest.raises(ValueError):
        save_plate(photo, [FoodSpec("a")], "arriba", tmp_path)
    with pytest.raises(ValueError):
        save_plate(photo, specs, "costado", tmp_path)
    plate, dest = save_plate(photo, specs, "arriba", tmp_path, ["", "casero"])
    assert plate == "p001" and dest == tmp_path / "fotos" / "p001_arriba.jpg"
    assert Image.open(dest).format == "JPEG"
    plate2, dest2 = save_plate(photo, specs[:1], "45", tmp_path)
    assert plate2 == "p002" and dest.exists() and dest2.exists()
    w = pd.read_csv(tmp_path / "pesadas.csv", dtype={"plato": str}, keep_default_na=False)
    assert list(w.columns) == ["plato", "comida", "gramos", "notas"]
    assert w.plato.tolist() == ["p001", "p001", "p002"]
    assert w.comida.tolist() == ["milanesa, frita", "puré", "milanesa, frita"]
    assert w.gramos.tolist() == [182, 240.5, 182] and w.notas.tolist() == ["", "casero", ""]


def test_save_plate_copies_jpeg_bytes(tmp_path):
    photo = tmp_path / "in.jpg"
    Image.new("RGB", (64, 48), "blue").save(photo)
    _, dest = save_plate(photo, [FoodSpec("a", grams=1)], "45", tmp_path)
    assert dest.read_bytes() == photo.read_bytes()


def test_canonical_crop_puts_the_plate_at_the_atlas_scale():
    from PIL import ImageDraw

    from food_nutrition.scale import ATLAS_PLATE_PX, PX_PER_CM, Plate, canonical_crop, zoom_factor

    # a 20 cm white plate, 400 px wide, centred at (300, 500) in a 600 x 800 portrait photo
    im = Image.new("RGB", (600, 800), (40, 40, 40))
    ImageDraw.Draw(im).ellipse((100, 380, 500, 620), fill=(255, 255, 255))
    out = canonical_crop(im, Plate(300, 500, 400, 20))
    assert out.shape == (336, 448, 3)
    cols = np.flatnonzero(out[168, :, 0] > 128)  # the plate's row at the centre of the output
    assert abs((cols[-1] - cols[0] + 1) - PX_PER_CM * 20) <= 3  # 20 cm -> 20 cm at the atlas scale
    assert abs((cols[0] + cols[-1]) / 2 - 224) <= 2  # centred on the plate
    assert out[5, 5].tolist() == [40, 40, 40]  # outside the photo: its border colour, not black
    # a plate as big as the atlas one and as wide as it appears there -> same view as the plain crop
    atlas_like = Plate(224, 168, ATLAS_PLATE_PX, ATLAS_PLATE_PX / PX_PER_CM)
    assert abs(zoom_factor(atlas_like, 448, 336) - 1) < 1e-9
