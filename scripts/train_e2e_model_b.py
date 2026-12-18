"""Train Model B end to end (backbone unfrozen), warm-started from Model A + the frozen Model B.

    uv run scripts/train_e2e_model_b.py --depth da2_metric --lr 1e-4 --aux 1 --seed 0
    uv run scripts/train_e2e_model_b.py --depth da2_metric --epochs 1 --limit 64   # smoke test

Recipe: same portion loss and Model B architecture as the best Optuna trial; layer-wise LR decay
on the backbone (bottom layer at 0.03 x lr, as in Model A); Model B and the ingredient head at lr;
AdamW, warmup + cosine, bf16, grad clip 1.0. Loss = portion loss + aux x BCE(ingredients).
Each epoch is scored on val like the frozen runs (true ingredients as queries); the best epoch
is kept and then also evaluated with Model A's predicted ingredients (the whole system):

  pred_q       queries from the original, frozen Model A (same as the frozen runs)
  pred_q_own   queries from this network's own ingredient head (only if aux > 0), thresholds
               tuned on val as for Model A

-> runs/model_b_e2e/<run>/{log.csv, result.json, best.pt}
"""

import argparse
import copy
import dataclasses
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from food_nutrition import metrics as M
from food_nutrition.losses import bce
from food_nutrition.model_a import backbones
from food_nutrition.model_a.data import load_targets
from food_nutrition.model_a.model import IngredientClassifier, param_groups
from food_nutrition.model_b.data import build_targets, depth_stats, hidden_density, predicted_queries
from food_nutrition.model_b.e2e import EndToEndPortion, ImagePortionDataset
from food_nutrition.model_b.train import Config, deploy_density, dish_metrics, loss_scales, make_model, portion_loss

FROZEN = Path("runs/model_b/final")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", default="da2_metric", help="da2_metric | da2_rel | sensor | none")
    ap.add_argument("--lr", type=float, default=1e-4, help="peak LR of Model B, the head and the top backbone layer")
    ap.add_argument("--aux", type=float, default=1.0, help="weight of the ingredient BCE term")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmup-epochs", type=float, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--bottom-lr-scale", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="use only the first N train/val dishes (smoke test)")
    ap.add_argument("--out", type=Path, default=Path("runs/model_b_e2e"))
    return ap.parse_args()


def run_name(a) -> str:
    return f"{a.depth}_lr{a.lr:g}_aux{a.aux:g}_s{a.seed}"


@torch.inference_mode()
def predict(model, loader, norm, q_override: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(grams per query, ingredient probabilities) for every dish of the loader."""
    model.eval()
    grams, probs = [], []
    for x, depth, q, _, _, _, idx in loader:
        if q_override is not None:
            q = torch.from_numpy(q_override[idx.numpy()])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g, logits = model(norm(x), depth.cuda(non_blocking=True), q.cuda(non_blocking=True))
        grams.append(g.float().cpu())
        probs.append(torch.sigmoid(logits.float()).cpu())
    return torch.cat(grams).numpy(), torch.cat(probs).numpy()


def main() -> None:
    a = parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    out = a.out / run_name(a)
    out.mkdir(parents=True, exist_ok=True)
    src = None if a.depth == "none" else a.depth

    # warm start: the selected Model A and the frozen-feature Model B with the same depth and seed
    sel = json.loads(Path("data/model_a_selected.json").read_text())
    _, Ytr = load_targets("train")
    _, Yva = load_targets("val")
    clf = IngredientClassifier(sel["backbone"], Ytr.shape[1], drop_path=0.1, pretrained=False)
    clf.load_state_dict(torch.load(sel["checkpoint"], map_location="cpu")["model"])
    frozen = torch.load(FROZEN / f"{a.depth if src else 'nodepth'}_s{a.seed}" / "best.pt", map_location="cpu")
    cfg = Config(**frozen["config"])
    assert cfg.depth_source == src, (cfg.depth_source, src)
    t_tr, t_va = build_targets("train"), build_targets("val")
    portion = make_model(cfg, t_tr.hidden_idx + 1, clf.backbone.num_features, tuple(frozen["grid_hw"]))
    portion.load_state_dict(frozen["model"])
    model = EndToEndPortion(clf, portion).cuda().to(memory_format=torch.channels_last)

    mean, std = backbones.norm_stats(clf.backbone)
    mean_t = torch.tensor(mean, device="cuda").view(1, 3, 1, 1)
    std_t = torch.tensor(std, device="cuda").view(1, 3, 1, 1)

    def norm(x: torch.Tensor) -> torch.Tensor:
        x = x.cuda(non_blocking=True).float() / 255
        return ((x - mean_t) / std_t).contiguous(memory_format=torch.channels_last)

    dnorm = depth_stats(src) if src else (0.0, 1.0)
    dep = {s: np.load(f"data/cache/depth_{src}_{s}.npy") if src else None for s in ("train", "val")}
    tr_ds = ImagePortionDataset("train", t_tr, Ytr, dep["train"], dnorm, train=True)
    va_ds = ImagePortionDataset("val", t_va, Yva, dep["val"], dnorm, train=False)
    if a.limit:
        tr_ds, va_ds = Subset(tr_ds, range(a.limit)), Subset(va_ds, range(a.limit))
    g = torch.Generator().manual_seed(a.seed)
    tr_dl = DataLoader(tr_ds, batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=a.workers,
                       pin_memory=True, persistent_workers=True, generator=g)
    va_dl = DataLoader(va_ds, batch_size=64, num_workers=a.workers, pin_memory=True, persistent_workers=True)
    n_va = len(va_ds)
    totals_va = t_va.dish_totals[:n_va]
    dens_true = deploy_density(t_va, hidden_density(t_tr))[:n_va]

    groups = param_groups(clf, a.weight_decay, a.bottom_lr_scale)  # backbone (LLRD) + ingredient head
    groups.append({"params": list(portion.parameters()), "weight_decay": cfg.weight_decay, "lr_scale": 1.0})
    opt = torch.optim.AdamW(groups, lr=a.lr)
    total, warm = a.epochs * len(tr_dl), int(a.warmup_epochs * len(tr_dl))
    scale = loss_scales(t_tr)

    def lr_factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))

    # epoch 0 = the warm start itself, so we see whether unfreezing helps at all
    g0, p0 = predict(model, va_dl, norm)
    log = [{"epoch": 0, "train_loss": float("nan"), "val_map": M.map_macro(Yva[:n_va], p0),
            **dish_metrics(g0, dens_true, totals_va)}]
    print(f"ep  0 val mAP {log[0]['val_map']:.4f} mass {log[0]['mass_pmae']:.3f} kcal {log[0]['kcal_pmae']:.3f}",
          flush=True)
    best, best_state, step, t_start = log[0], copy.deepcopy(model.state_dict()), 0, time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for x, depth, q, grams, dens, y, _ in tr_dl:
            for grp in opt.param_groups:
                grp["lr"] = a.lr * grp["lr_scale"] * lr_factor(step)
            depth, q, grams, dens, y = (v.cuda(non_blocking=True) for v in (depth, q, grams, dens, y))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, logits = model(norm(x), depth, q)
            loss = portion_loss(pred.float(), grams, dens, (q >= 0).float(), cfg, scale)
            if a.aux:
                loss = loss + a.aux * bce(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            step += 1
        secs = time.time() - t0
        gv, pv = predict(model, va_dl, norm)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_map": M.map_macro(Yva[:n_va], pv),
               **dish_metrics(gv, dens_true, totals_va), "imgs_per_s": len(tr_dl) * a.batch_size / secs}
        log.append(row)
        pd.DataFrame(log).to_csv(out / "log.csv", index=False)
        if row["objective"] < best["objective"]:
            best, best_state = row, copy.deepcopy(model.state_dict())
        print(f"ep {epoch:>2} loss {row['train_loss']:.4f} val mAP {row['val_map']:.4f} "
              f"mass {row['mass_pmae']:.3f} kcal {row['kcal_pmae']:.3f} ({row['imgs_per_s']:.0f} img/s)", flush=True)

    # best epoch: whole-system evaluation with predicted ingredient lists
    model.load_state_dict(best_state)
    thr_a = np.array(json.loads(Path("data/model_a_thresholds.json").read_text())["thresholds"])
    probs_a = np.load("data/cache/a_probs_val.npy")
    q_a, dens_a = predicted_queries(probs_a, thr_a, t_va, t_tr, Q=32)
    g_true, p_own = predict(model, va_dl, norm)
    g_a, _ = predict(model, va_dl, norm, q_override=q_a)
    res = {"depth": a.depth, "lr": a.lr, "aux": a.aux, "seed": a.seed, "best_epoch": best["epoch"],
           "val_map_own": M.map_macro(Yva[:n_va], p_own),
           **{f"true_q/{k}": v for k, v in dish_metrics(g_true, dens_true, totals_va).items()},
           **{f"pred_q/{k}": v for k, v in dish_metrics(g_a, dens_a[:n_va], totals_va).items()}}
    if a.aux and not a.limit:
        thr_own = M.per_class_thresholds(Yva, p_own)
        q_own, dens_own = predicted_queries(p_own, thr_own, t_va, t_tr, Q=32)
        g_own, _ = predict(model, va_dl, norm, q_override=q_own)
        res |= {f"pred_q_own/{k}": v for k, v in dish_metrics(g_own, dens_own, totals_va).items()}
        np.save(out / "val_probs.npy", p_own)
    res |= {"minutes": (time.time() - t_start) / 60, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
            "args": {k: str(v) for k, v in vars(a).items()}, "config": dataclasses.asdict(cfg)}
    torch.save({"model": best_state, "config": dataclasses.asdict(cfg), "args": res["args"]}, out / "best.pt")
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("args", "config")}, indent=1))


if __name__ == "__main__":
    main()
