"""Plan v2 pieces: name queries, combined datasets, photo preprocessing."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from food_nutrition.model_a.data import IMG_HW, crop_resize_4x3
from food_nutrition.model_b.combined import ConcatPortionDataset, pad
from food_nutrition.model_b.data import PortionDataset, PortionTargets
from food_nutrition.model_b.model import PortionModel

N_NAMES, D_TEXT, T, C = 6, 8, 12, 16


def targets(n: int, Q: int, hidden: int, seed: int = 0) -> PortionTargets:
    rng = np.random.default_rng(seed)
    q = np.full((n, Q), -1)
    q[:, 0], q[:, 1] = rng.integers(0, hidden, n), hidden
    grams = np.where(q >= 0, rng.uniform(5, 100, (n, Q)), 0).astype(np.float32)
    dens = np.where((q >= 0)[..., None], 1.0, 0).astype(np.float32)
    totals = np.c_[grams.sum(1), (grams[..., None] * dens).sum(1)].astype(np.float32)
    return PortionTargets([f"d{seed}_{i}" for i in range(n)], q, grams, dens, totals)


def test_name_queries_hidden_is_last_index_and_extra_rows_work():
    torch.manual_seed(0)
    text = torch.randn(N_NAMES, D_TEXT)
    m = PortionModel(0, C, (3, 4), d_model=32, n_layers=1, n_heads=4, depth_fusion=None, query_text=text).eval()
    q = torch.tensor([[0, 3, N_NAMES, -1]])
    e = m.embed_queries(q.clamp(min=0))
    assert torch.allclose(e[0, 2], m.hidden_query)  # index n_names = HIDDEN
    out = m(torch.randn(1, T, C), torch.zeros(0), q)
    assert out[0, 3] == 0 and (out >= 0).all()
    # appending a new name row moves HIDDEN to the new end; old names keep their answers
    text2 = torch.cat([text, torch.randn(1, D_TEXT)])
    m2 = PortionModel(0, C, (3, 4), d_model=32, n_layers=1, n_heads=4, depth_fusion=None, query_text=text2).eval()
    state = dict(m.state_dict())
    state["query_text"] = text2
    m2.load_state_dict(state)
    x = torch.randn(1, T, C)
    a = m(x, torch.zeros(0), torch.tensor([[1, N_NAMES]]))
    b = m2(x, torch.zeros(0), torch.tensor([[1, N_NAMES + 1]]))
    assert torch.allclose(a, b, atol=1e-5)


def test_pad_and_concat_keep_global_indices():
    a, b = targets(5, 4, hidden=9), pad(targets(3, 2, hidden=9, seed=1), 4)
    assert b.q_idx.shape == (3, 4) and (b.q_idx[:, 2:] == -1).all() and b.grams[:, 2:].sum() == 0
    rng = np.random.default_rng(0)
    da = PortionDataset("a", a, rng.normal(size=(4, 5, T, C)).astype(np.float16), None, (0, 1), train=True)
    db = PortionDataset("b", b, rng.normal(size=(1, 3, T, C)).astype(np.float16), None, (0, 1), train=False)
    ds = ConcatPortionDataset([da, db])
    assert len(ds) == 8 and ds.t.q_idx.shape == (8, 4)
    tokens, _, q, g, *_, idx = ds[6]
    assert idx == 6 and torch.equal(q, torch.from_numpy(b.q_idx[1]))
    assert torch.equal(tokens, torch.from_numpy(db.feats[0, 1].astype(np.float32)))


def test_crop_resize_keeps_center_and_shape():
    img = np.zeros((1840, 2880, 3), np.uint8)
    img[:, 1440 - 10:1440 + 10] = 255  # vertical line at the center
    out = crop_resize_4x3(Image.fromarray(img))
    assert out.shape == (*IMG_HW, 3) and out.flags.writeable
    col = out[:, :, 0].mean(0)
    assert abs(int(np.argmax(col)) - IMG_HW[1] // 2) <= 2
    rgba = Image.new("RGBA", (400, 300), (0, 0, 0, 0))  # transparent -> white
    assert crop_resize_4x3(rgba).min() == 255


@pytest.mark.skipif(not Path("data/processed/smart24food_portions.parquet").exists(), reason="atlas not prepared")
def test_atlas_split_is_by_food():
    from food_nutrition import atlas

    p = atlas.portions()
    tr, va = atlas.split_by_food(p)
    f = p.set_index("image").food_id
    assert not set(f.loc[tr]) & set(f.loc[va])
    assert len(tr) + len(va) == len(p)


def test_own_photos_score():
    import importlib.util

    import pandas as pd

    spec = importlib.util.spec_from_file_location("eval_own", "scripts/eval_own_photos.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    df = pd.DataFrame({"foto": ["a", "a", "b"], "real_g": [100.0, 50.0, 200.0], "pred_g": [120.0, 50.0, 100.0],
                       "kcal_g": [2.0, 1.0, 1.0]})
    s = mod.score(df, "pred_g")
    assert s["%MAE gramos"] == pytest.approx(120 / 350)
    assert s["dentro ±25%"] == pytest.approx(2 / 3)
    assert s["%MAE total plato"] == pytest.approx((20 + 100) / 350)  # a: 170 vs 150, b: 100 vs 200
    assert s["%MAE kcal plato"] == pytest.approx((40 + 100) / 450)


def test_food_name_normalisation_and_brands():
    from food_nutrition.food_table import _branded, norm_words

    assert norm_words("Tomates") == norm_words("tomate")
    assert norm_words("asado") == norm_words("asada")
    assert norm_words("nueces") == ["nuez"]
    assert norm_words("Café con leche") == ["cafe", "lech"]
    assert norm_words("Ñoquis de papa") == norm_words("ñoqui papa")
    assert _branded("Agua saborizada Aquarius, varios sabores")
    assert _branded("Alfajor triple relleno con dulce de leche tipo Tofi")
    assert not _branded("Facturas simples (Medialuna dulce)")
    assert not _branded("Ñoquis preparados a partir de polvo premezcla, SIN TACC")


def test_parse_food_corrections():
    from food_nutrition.infer import parse_food

    s = parse_food("3 huevos fritos")
    assert (s.name, s.count, s.grams) == ("huevos fritos", 3, None)
    s = parse_food("150 g de huevo")
    assert (s.name, s.grams, s.count) == ("huevo", 150, None)
    s = parse_food("2 tostadas @ Pan de molde con salvado (rodaja)")
    assert (s.name, s.count, s.pick) == ("tostadas", 2, "Pan de molde con salvado (rodaja)")
    s = parse_food("1 brownie proteico [kcal=350 prot=25,5 unidad=60]")
    assert s.name == "brownie proteico" and s.count == 1 and s.unit_g == 60
    assert s.per_100g[0] == 350 and s.per_100g[3] == 25.5 and np.isnan(s.per_100g[1])
    assert parse_food("milanesa a caballo").count is None
    with pytest.raises(ValueError):
        parse_food("x [azucar=3]")
