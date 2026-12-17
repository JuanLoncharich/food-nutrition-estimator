import pandas as pd
import pytest

from food_nutrition.nutrition5k import check_sums, parse_dish_metadata
from food_nutrition.splits import group_incremental_scans, group_split

ROW1 = "dish_1000,150,100,2.2,22.2,4.5,ingr_0000000001,rice,80,104,0.2,22,2,ingr_0000000002,egg,20,30,2,0.2,2.5"
ROW2 = "dish_1030,10,5,0,2,0.5,ingr_0000000003,lettuce,5,10,0,2,0.5"


def write(tmp_path, *rows):
    p = tmp_path / "meta.csv"
    p.write_text("\n".join(rows) + "\n")
    return p


def test_parse_variable_length_rows(tmp_path):
    dishes, ingrs = parse_dish_metadata(write(tmp_path, ROW1, ROW2), cafe=1)
    assert dishes.num_ingrs.tolist() == [2, 1]
    assert ingrs.ingr_name.tolist() == ["rice", "egg", "lettuce"]
    assert ingrs.grams.tolist() == [80, 20, 5]
    assert ingrs.position.tolist() == [0, 1, 0]


def test_parse_rejects_shifted_row(tmp_path):
    with pytest.raises(ValueError):
        parse_dish_metadata(write(tmp_path, ROW1 + ",extra"), cafe=1)


def test_check_sums_flags_only_real_mismatch(tmp_path):
    dishes, ingrs = parse_dish_metadata(write(tmp_path, ROW1, ROW2), cafe=1)
    bad = check_sums(dishes, ingrs)
    # dish_1000: kcal total 150 vs 134 summed -> flagged; mass 100 == 100 -> fine
    assert set(zip(bad.dish_id, bad.quantity)) == {("dish_1000", "kcal")}


def ingr_rows(spec):
    return pd.DataFrame([{"dish_id": d, "ingr_id": i, "grams": g} for d, items in spec.items() for i, g in items])


def test_grouping_chains_incremental_scans():
    ingrs = ingr_rows({
        "dish_1000": [("a", 50)],
        "dish_1040": [("a", 50), ("b", 30)],            # same plate + b
        "dish_1090": [("a", 50), ("b", 30), ("c", 9)],  # same plate + c
        "dish_1100": [("a", 70)],                       # a's grams changed -> new plate
        "dish_9000": [("a", 70), ("d", 5)],             # contained, but hours later -> new plate
    })
    plates = group_incremental_scans(ingrs)
    assert plates.tolist() == ["dish_1000"] * 3 + ["dish_1100", "dish_9000"]


def test_labels_visibility_other_and_empty_plate(monkeypatch):
    from food_nutrition import labels as L

    monkeypatch.setattr(L, "MIN_TRAIN_DISHES", 2)
    rows = pd.DataFrame([
        # dish, ingredient id, name, grams
        ("d1", "i_rice", "rice", 100), ("d1", "i_salt", "salt", 0.3), ("d1", "i_dep", "deprecated", 140),
        ("d2", "i_rice", "rice", 80), ("d2", "i_kiwi", "kiwi", 50), ("d2", "i_dep", "deprecated", 140),
        ("d3", "i_nut", "walnut", 2.0),   # 2 g but 20% of a 10 g dish -> visible
        ("d4", "i_plate", "plate only", 86),
    ], columns=["dish_id", "ingr_id", "ingr_name", "grams"])
    mass = pd.Series({"d1": 240.3, "d2": 270, "d3": 10, "d4": 86})

    vis = L.visible_mask(rows, mass)
    assert vis.tolist() == [True, False, True, True, True, True, True, False]
    classes = L.build_classes(rows[vis])
    # rice is in 2 dishes -> own class; kiwi/walnut rare and deprecated unknown -> other
    assert classes.ingr_name.tolist() == ["rice", "other"]
    out = L.assign_classes(rows, mass, classes).set_index(["dish_id", "ingr_name"]).class_name
    assert out[("d1", "rice")] == "rice" and out[("d1", "deprecated")] == "other"
    assert out[("d3", "walnut")] == "other"
    assert pd.isna(out[("d1", "salt")]) and pd.isna(out[("d4", "plate only")])


def test_group_split_keeps_plates_whole():
    plates = pd.Series({f"dish_{i}": f"dish_{i - i % 3}" for i in range(30)})
    train, val = group_split(list(plates.index), plates, frac=0.2, seed=0)
    assert set(plates[train]).isdisjoint(set(plates[val]))
    assert len(train) + len(val) == 30 and len(val) >= 6
