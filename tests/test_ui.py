"""The photo app's logic (food_nutrition.ui), without Gradio or models."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from food_nutrition.infer import FoodSpec, Item
from food_nutrition.ui import (AUTO, all_weighed, is_portrait, next_plate_id, notes_for, pick_choices, results,
                               save_plate, spec_from_row)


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


class FakeLookup:
    t = pd.DataFrame({"food": ["Arroz blanco hervido", "Arroz con leche", "Banana", "Zapallo"]})

    def match(self, name, k):
        return self.t.head(k)


def test_pick_choices_best_first_then_whole_table_once():
    best, choices = pick_choices(FakeLookup(), "arroz", 2)
    assert best == ["Arroz blanco hervido", "Arroz con leche"]
    assert choices == [AUTO, *best, "Banana", "Zapallo"]
    assert pick_choices(FakeLookup(), "")[0] == []


def item(query, grams, grams_from, model_g, per_g=(2.0, 0.1, 0.2, 0.1)):
    return Item(query, grams, "X (atlas)", np.array(per_g), (), grams_from, model_g)


def test_results_sources_hidden_and_totals():
    specs = [FoodSpec("huevos", count=3), FoodSpec("pan", grams=50), FoodSpec("tomate"), FoodSpec("flan", count=1)]
    items = [item("huevos", 180, "3 x 60 g (99 by the model)", 99), item("pan", 50, "you (47 by the model)", 47),
             item("tomate", 80, "model", 80), item("flan", 120, "model (no unit weight: add [unidad=<g>])", 120)]
    df = results(specs, items, 10, np.array([8.0, 0.9, 0, 0]))
    assert df["gramos de"].tolist()[:3] == ["cantidad × unidad (3 x 60 g)", "pesado", "modelo"]
    assert df["gramos de"][3].startswith("modelo (sin peso por unidad")
    assert df["gramos del modelo"].tolist()[:2] == [99, 47]
    assert df.comida.iloc[-2] == "invisible (aceite, sal)" and df.kcal.iloc[-2] == 80
    assert df.comida.iloc[-1] == "TOTAL" and df.gramos.iloc[-1] == 440 and df["gramos del modelo"].iloc[-1] == 356 and df.kcal.iloc[-1] == 2 * 430 + 80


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
