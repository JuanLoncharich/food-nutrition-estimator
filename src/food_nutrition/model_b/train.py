"""Training / evaluation of Model B (used by the Optuna search and the final runs)."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from food_nutrition.model_b.data import PortionDataset, PortionTargets, hidden_density
from food_nutrition.model_b.model import PortionModel

TOTALS = ["mass", "kcal", "fat", "carb", "protein"]


@dataclass
class Config:
    depth_source: str | None = "da2_rel"   # None, da2_rel, da2_metric, sensor
    depth_fusion: str = "sum"              # sum | concat (ignored when depth_source is None)
    d_model: int = 256
    n_layers: int = 3
    n_heads: int = 8
    ff_mult: int = 4
    dropout: float = 0.1
    lr: float = 3e-4
    weight_decay: float = 0.05
    w_kcal: float = 0.5   # per-ingredient loss: (1-w) * gram error + w * kcal error
    w_dish: float = 0.5   # weight of the dish-total term
    w_log: float = 0.0    # share of the per-ingredient term measured in log grams (relative error)
    log_offset: float = 10.0  # grams added before the log, so 1-2 g ingredients don't dominate
    epochs: int = 60
    batch_size: int = 32
    seed: int = 0


def portion_loss(pred, grams, dens, mask, cfg: Config, scale: dict) -> torch.Tensor:
    """Errors in grams and in kcal (= gram error x kcal/g), per ingredient and per dish total.

    Each term is divided by a typical size from train (mean ingredient grams/kcal, mean dish
    grams/kcal), so the weights w_kcal / w_dish compare like with like. With w_log > 0 that share
    of the per-ingredient term is |log(pred + c) - log(grams + c)|: a relative error, the same for
    20 g off 100 g as for 60 g off 300 g.
    """
    diff = (pred - grams) * mask
    kdiff = diff * dens[..., 0]
    n = mask.sum().clamp(min=1)
    per_ing = ((1 - cfg.w_kcal) * diff.abs().sum() / scale["g"] + cfg.w_kcal * kdiff.abs().sum() / scale["k"]) / n
    if cfg.w_log:
        c = cfg.log_offset
        rel = ((torch.log(pred.clamp(min=0) + c) - torch.log(grams + c)).abs() * mask).sum() / n
        per_ing = (1 - cfg.w_log) * per_ing + cfg.w_log * rel
    dish = ((1 - cfg.w_kcal) * diff.sum(1).abs() / scale["dg"] + cfg.w_kcal * kdiff.sum(1).abs() / scale["dk"]).mean()
    return per_ing + cfg.w_dish * dish


def loss_scales(t: PortionTargets) -> dict:
    m = t.q_idx >= 0
    kcal = t.grams * t.density[..., 0]
    return {"g": float(t.grams[m].mean()), "k": float(kcal[m].mean()),
            "dg": float(t.dish_totals[:, 0].mean()), "dk": float(t.dish_totals[:, 1].mean())}


def dish_metrics(pred_grams: np.ndarray, dens: np.ndarray, totals: np.ndarray) -> dict:
    """MAE and %MAE (MAE / mean truth, as in the Nutrition5k paper) of dish totals."""
    pred_tot = np.concatenate([pred_grams.sum(1, keepdims=True), (pred_grams[..., None] * dens).sum(1)], axis=1)
    out = {}
    for k, name in enumerate(TOTALS):
        mae = np.abs(pred_tot[:, k] - totals[:, k]).mean()
        out[f"{name}_mae"] = float(mae)
        out[f"{name}_pmae"] = float(mae / totals[:, k].mean())
    out["objective"] = (out["mass_pmae"] + out["kcal_pmae"]) / 2
    return out


def deploy_density(t: PortionTargets, hidden_dens: np.ndarray) -> np.ndarray:
    """What the app knows: table density per class (= true here), user's answer for `other`
    (= true), and only the train-average density for HIDDEN."""
    d = t.density.copy()
    d[t.q_idx == t.hidden_idx] = hidden_dens
    return d


def make_model(cfg: Config, n_query_types: int, img_dim: int, grid_hw, query_text=None) -> PortionModel:
    return PortionModel(n_query_types, img_dim, grid_hw, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.ff_mult,
                        cfg.dropout, cfg.depth_fusion if cfg.depth_source else None, query_text)


@torch.no_grad()
def predict(model, ds: PortionDataset, device: str, q_override: np.ndarray | None = None) -> np.ndarray:
    model.eval()
    out = []
    for tokens, depth, q, _, _, _, idx in DataLoader(ds, batch_size=64, num_workers=2):
        if q_override is not None:
            q = torch.from_numpy(q_override[idx.numpy()])
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            g = model(tokens.to(device), depth.to(device), q.to(device))
        out.append(g.float().cpu())
    return torch.cat(out).numpy()


def fit(cfg: Config, train_ds: PortionDataset, val_ds: PortionDataset, grid_hw, device: str = "cuda",
        report=None, query_text=None) -> tuple[dict, dict, list[dict]]:
    """Train; after each epoch evaluate dish totals on val (true queries). `report(epoch, objective)`
    may raise to stop early (Optuna pruning). `query_text`: see PortionModel.
    Returns (best metrics, best state_dict, history)."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    t = train_ds.t
    model = make_model(cfg, t.hidden_idx + 1, train_ds.feats.shape[-1], grid_hw, query_text).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True, num_workers=4,
                        persistent_workers=True, generator=torch.Generator().manual_seed(cfg.seed))
    total, warm = cfg.epochs * len(loader), len(loader) * 2
    scale = loss_scales(t)
    hid = hidden_density(t)
    val_dens = deploy_density(val_ds.t, hid)
    best, best_state, hist, step = {"objective": math.inf}, None, [], 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for tokens, depth, q, g, dens, _, _ in loader:
            f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))
            for grp in opt.param_groups:
                grp["lr"] = cfg.lr * f
            tokens, depth, q, g, dens = (x.to(device, non_blocking=True) for x in (tokens, depth, q, g, dens))
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                pred = model(tokens, depth, q)
            loss = portion_loss(pred.float(), g, dens, (q >= 0).float(), cfg, scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            step += 1
        m = dish_metrics(predict(model, val_ds, device), val_dens, val_ds.t.dish_totals)
        hist.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **m})
        if m["objective"] < best["objective"]:
            best, best_state = {"epoch": epoch, **m}, copy.deepcopy(model.state_dict())
        if report is not None:
            report(epoch, m["objective"])
    return best, best_state, hist
