"""Fine-tune one backbone for multi-label ingredient recognition (Model A).

    uv run scripts/train_model_a.py --backbone dinov2_vits14 --lr 1e-4 --seed 0
    uv run scripts/train_model_a.py --backbone dinov2_vits14 --epochs 1   # smoke test

Recipe (same for every backbone): full fine-tuning with layer-wise LR decay, AdamW,
linear warmup + cosine, bf16 autocast, grad clip 1.0, drop path 0.1, flips + mild affine +
brightness/contrast. The checkpoint of the epoch with the best val mAP is kept.

-> runs/model_a/<run>/{log.csv, summary.json, best.pt, val_probs.npy}
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from food_nutrition import metrics as M
from food_nutrition.losses import LOSSES
from food_nutrition.model_a import backbones
from food_nutrition.model_a.data import (CachedDishImages, cached_eval_transform, load_targets,
                                         train_transform)
from food_nutrition.model_a.model import IngredientClassifier, param_groups


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=list(backbones.BACKBONES))
    ap.add_argument("--lr", type=float, default=1e-4, help="peak LR of the head / top layer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loss", default="bce", choices=list(LOSSES))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmup-epochs", type=float, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--bottom-lr-scale", type=float, default=0.03)
    ap.add_argument("--drop-path", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--out", type=Path, default=Path("runs/model_a"))
    ap.add_argument("--no-ckpt", action="store_true", help="don't save best.pt (saves disk in sweeps)")
    return ap.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.inference_mode()
def predict(model, loader) -> np.ndarray:
    model.eval()
    out = []
    for x, _, _ in loader:
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(x).float()).cpu())
    return torch.cat(out).numpy()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    run = args.out / f"{args.backbone}_lr{args.lr:g}_s{args.seed}_{args.loss}"
    run.mkdir(parents=True, exist_ok=True)

    _, Ytr = load_targets(args.train_split)
    _, Yva = load_targets(args.val_split)
    model = IngredientClassifier(args.backbone, Ytr.shape[1], drop_path=args.drop_path).cuda()
    model = model.to(memory_format=torch.channels_last)
    model.init_head_bias(torch.from_numpy(Ytr.mean(0)).cuda())
    mean, std = backbones.norm_stats(model.backbone)

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(CachedDishImages(args.train_split, train_transform(mean, std), Ytr), batch_size=args.batch_size,
                              shuffle=True, drop_last=True, num_workers=args.workers, pin_memory=True,
                              persistent_workers=True, generator=g)
    val_loader = DataLoader(CachedDishImages(args.val_split, cached_eval_transform(mean, std), Yva), batch_size=64,
                            num_workers=args.workers, pin_memory=True, persistent_workers=True)

    groups = param_groups(model, args.weight_decay, args.bottom_lr_scale)
    opt = torch.optim.AdamW(groups, lr=args.lr)
    loss_fn = LOSSES[args.loss]
    total = args.epochs * len(train_loader)
    warm = int(args.warmup_epochs * len(train_loader))

    def lr_factor(step: int) -> float:  # linear warmup, then cosine to 0
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))

    log, best, step, t_start = [], {"val_map": -1.0}, 0, time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for x, y, _ in train_loader:
            for grp in opt.param_groups:
                grp["lr"] = args.lr * grp["lr_scale"] * lr_factor(step)
            x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
            y = y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            step += 1
        train_time = time.time() - t0

        P = predict(model, val_loader)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_map": M.map_macro(Yva, P),
               **{f"val_{k}@0.5": v for k, v in M.f1_scores(Yva, P, 0.5).items()},
               "imgs_per_s": len(train_loader) * args.batch_size / train_time}
        log.append(row)
        pd.DataFrame(log).to_csv(run / "log.csv", index=False)
        if row["val_map"] > best["val_map"]:
            best = row
            np.save(run / "val_probs.npy", P)
            if not args.no_ckpt:
                torch.save({"model": model.state_dict(), "args": vars(args) | {"out": str(args.out)}}, run / "best.pt")
        print(f"ep {epoch:>2} loss {row['train_loss']:.4f} val mAP {row['val_map']:.4f} "
              f"F1mi {row['val_f1_micro@0.5']:.3f} ({row['imgs_per_s']:.0f} img/s)", flush=True)

    thr, f1_best = M.best_global_threshold(Yva, np.load(run / "val_probs.npy"))
    summary = {"args": vars(args) | {"out": str(args.out)}, "best_epoch": best["epoch"],
               "val_map": best["val_map"], "val_f1_micro@0.5": best["val_f1_micro@0.5"],
               "val_f1_macro@0.5": best["val_f1_macro@0.5"], "val_f1_micro@best_thr": f1_best,
               "best_thr": thr, "final_epoch_val_map": log[-1]["val_map"],
               "minutes": (time.time() - t_start) / 60,
               "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
    (run / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
