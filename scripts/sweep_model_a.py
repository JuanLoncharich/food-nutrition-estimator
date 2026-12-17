"""Run the Model A fine-tuning plan; resumable (runs with a summary.json are skipped).

    uv run scripts/sweep_model_a.py lr      # 3 backbones x 3 LRs, seed 0, no checkpoints
    uv run scripts/sweep_model_a.py seeds   # best LR per backbone, seeds 1 and 2 (+ seed 0 again with ckpt)
    uv run scripts/sweep_model_a.py asl --backbone <winner>   # same LR, ASL loss, 3 seeds
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from food_nutrition.model_a.backbones import BACKBONES

OUT = Path("runs/model_a")
# 1e-3 added after convnext_tiny_in22k peaked at the old top edge (3e-4); run for all backbones.
LR_GRID = [3e-5, 1e-4, 3e-4, 1e-3]


def run_name(backbone: str, lr: float, seed: int, loss: str) -> str:
    return f"{backbone}_lr{lr:g}_s{seed}_{loss}"


def run(backbone: str, lr: float, seed: int, loss: str = "bce", ckpt: bool = False, out: Path = OUT) -> dict:
    d = out / run_name(backbone, lr, seed, loss)
    if not (d / "summary.json").exists() or (ckpt and not (d / "best.pt").exists()):
        cmd = [sys.executable, "scripts/train_model_a.py", "--backbone", backbone, "--lr", str(lr),
               "--seed", str(seed), "--loss", loss, "--out", str(out)] + ([] if ckpt else ["--no-ckpt"])
        print(">>", " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, check=True)
    s = json.loads((d / "summary.json").read_text())
    print(f"   {d.name}: val mAP {s['val_map']:.4f} (epoch {s['best_epoch']}), {s['minutes']:.1f} min", flush=True)
    return s


def best_lr(backbone: str) -> float:
    scores = {lr: json.loads((OUT / run_name(backbone, lr, 0, "bce") / "summary.json").read_text())["val_map"]
              for lr in LR_GRID}
    return max(scores, key=scores.get)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["lr", "seeds", "asl"])
    ap.add_argument("--backbone", choices=list(BACKBONES))
    args = ap.parse_args()
    if args.stage == "lr":
        for b in BACKBONES:
            for lr in LR_GRID:
                run(b, lr, seed=0)
    elif args.stage == "seeds":
        for b in BACKBONES:  # first finish any LR-grid run that is missing (grid may have grown)
            for lr in LR_GRID:
                run(b, lr, seed=0)
        for b in BACKBONES:
            lr = best_lr(b)
            for seed in (1, 2):
                run(b, lr, seed, ckpt=True)
    else:
        lr = best_lr(args.backbone)
        for seed in (0, 1, 2):
            run(args.backbone, lr, seed, loss="asl", ckpt=True)


if __name__ == "__main__":
    main()
