import numpy as np
import torch

from food_nutrition.model_b import data as D
from food_nutrition.model_b.data import PortionDataset, PortionTargets
from food_nutrition.model_b.model import PortionModel
from food_nutrition.model_b.train import Config, dish_metrics, fit, portion_loss

N, Q, T, C, HID = 8, 4, 12, 16, 5  # dishes, query slots, tokens (3x4 grid), token dim, HIDDEN index


def toy(seed=0) -> tuple[PortionTargets, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q = np.full((N, Q), -1)
    q[:, 0], q[:, 1], q[:, 2] = rng.integers(0, HID, N), (rng.integers(0, HID, N) + 1) % HID, HID
    grams = np.where(q >= 0, rng.uniform(5, 100, (N, Q)), 0).astype(np.float32)
    dens = np.where((q >= 0)[..., None], rng.uniform(0, 3, (N, Q, 4)), 0).astype(np.float32)
    totals = np.c_[grams.sum(1), (grams[..., None] * dens).sum(1)].astype(np.float32)
    t = PortionTargets([f"d{i}" for i in range(N)], q, grams, dens, totals)
    feats = rng.normal(size=(4, N, T, C)).astype(np.float16)
    depth = rng.uniform(0.3, 0.4, (N, 168, 224)).astype(np.float16)
    return t, feats, depth


def test_depth_flip_matches_feature_variant(monkeypatch):
    t, feats, depth = toy()
    ds = PortionDataset("x", t, feats, depth, (0.35, 0.03), train=True)
    for v, axes in D.FLIPS.items():
        monkeypatch.setattr(np.random, "randint", lambda n, v=v: v)
        tokens, d, *_ = ds[0]
        assert torch.equal(tokens, torch.from_numpy(feats[v, 0].astype(np.float32)))
        expected = (np.flip(depth[0].astype(np.float32), axes) - 0.35) / 0.03 if axes else (depth[0].astype(np.float32) - 0.35) / 0.03
        assert np.allclose(d[0].numpy(), expected, atol=1e-3)


def test_model_masks_padding_and_is_nonnegative():
    t, feats, depth = toy()
    for fusion in (None, "sum", "concat"):
        m = PortionModel(HID + 1, C, (3, 4), d_model=32, n_layers=1, n_heads=4, depth_fusion=fusion)
        out = m(torch.randn(N, T, C), torch.randn(N, 2, 168, 224), torch.from_numpy(t.q_idx))
        assert out.shape == (N, Q)
        assert (out[torch.from_numpy(t.q_idx) < 0] == 0).all() and (out >= 0).all()


def test_loss_zero_at_truth_and_metrics_exact():
    t, _, _ = toy()
    g, dens = torch.from_numpy(t.grams), torch.from_numpy(t.density)
    mask = torch.from_numpy((t.q_idx >= 0).astype(np.float32))
    scale = {"g": 1.0, "k": 1.0, "dg": 1.0, "dk": 1.0}
    assert portion_loss(g, g, dens, mask, Config(), scale).item() == 0
    m = dish_metrics(t.grams + 10 * (t.q_idx == HID), t.density, t.dish_totals)  # +10 g on HIDDEN only
    assert np.isclose(m["mass_mae"], 10)


def test_fit_runs_on_cpu():
    t, feats, depth = toy()
    tr = PortionDataset("x", t, feats, depth, (0.35, 0.03), train=True)
    va = PortionDataset("x", t, feats[:1], depth, (0.35, 0.03), train=False)
    cfg = Config(d_model=32, n_layers=1, n_heads=4, epochs=2, batch_size=4)
    best, state, hist = fit(cfg, tr, va, (3, 4), device="cpu")
    assert len(hist) == 2 and np.isfinite(best["objective"]) and state is not None
