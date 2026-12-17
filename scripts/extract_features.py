"""Run each frozen backbone once over the images and cache one vector per dish.

    uv run scripts/extract_features.py                         # all backbones, train + val
    uv run scripts/extract_features.py --backbones dinov2_vits14 --splits train val

-> data/features/<backbone>/<split>.pt  {"dish_ids": [...], "features": FloatTensor[n, d]}
Test splits are deliberately not extracted yet: model selection happens on val only.
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from food_nutrition.model_a import backbones
from food_nutrition.model_a.data import DishImages, eval_transform, split_ids

OUT = Path("data/features")


@torch.inference_mode()
def extract(name: str, splits: list[str], batch_size: int, workers: int) -> None:
    model = backbones.create(name).cuda().eval().to(memory_format=torch.channels_last)
    tf = eval_transform(*backbones.norm_stats(model))
    (OUT / name).mkdir(parents=True, exist_ok=True)
    for split in splits:
        ids = split_ids(split)
        loader = DataLoader(DishImages(ids, tf), batch_size=batch_size, num_workers=workers, pin_memory=True)
        feats, t0 = [], time.time()
        for x, _, _ in loader:
            x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feats.append(backbones.pooled(model, x).float().cpu())
        f = torch.cat(feats)
        torch.save({"dish_ids": ids, "features": f}, OUT / name / f"{split}.pt")
        print(f"{name:<22} {split:<6} {tuple(f.shape)}  {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=list(backbones.BACKBONES))
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    for name in args.backbones:
        extract(name, args.splits, args.batch_size, args.workers)


if __name__ == "__main__":
    main()
