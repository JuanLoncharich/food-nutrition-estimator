"""Freeze the selected Model A and cache everything Model B needs.

1. Per-class decision thresholds, tuned on val (F1-max; classes with < 3 val positives use the
   single best global threshold).
2. Spatial image tokens from the frozen backbone, for train under the 4 flip variants
   (none, h, v, h+v) and for val/test/test_cafe2 unflipped. ViT patch tokens are 2x2
   average-pooled (24x32 -> 12x16) to keep memory sane.
3. Model A probabilities for every split (for end-to-end evaluation of Model B).

    uv run scripts/prepare_model_b.py     # after scripts/select_model_a.py
-> data/cache/b_feats_<split>.npy (V, N, T, C) float16, data/cache/a_probs_<split>.npy,
   data/model_a_thresholds.json, data/cache/b_feats_meta.json
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from food_nutrition import metrics as M
from food_nutrition.model_a import backbones
from food_nutrition.model_a.data import cached_images, load_targets
from food_nutrition.model_a.model import IngredientClassifier
from food_nutrition.model_b.data import FLIPS

CACHE = Path("data/cache")
SPLITS = ["train", "val", "test", "test_cafe2"]


def thresholds(Y: np.ndarray, P: np.ndarray) -> np.ndarray:
    g_thr, _ = M.best_global_threshold(Y, P)
    thr = np.full(Y.shape[1], g_thr)
    grid = np.linspace(0.05, 0.95, 91)
    for c in range(Y.shape[1]):
        if Y[:, c].sum() >= 3:
            f1 = [M.f1_scores(Y[:, [c]], P[:, [c]], t)["f1_micro"] for t in grid]
            thr[c] = grid[int(np.argmax(f1))]
    return thr


@torch.inference_mode()
def tokens_and_probs(model: IngredientClassifier, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    bb = model.backbone
    f = bb.forward_features(x)
    if backbones.is_vit(bb):
        cls, patches = f[:, 0], f[:, bb.num_prefix_tokens:]
        pooled = torch.cat([cls, patches.mean(1)], dim=1)
        h, w = x.shape[-2] // 14, x.shape[-1] // 14
        grid = patches.transpose(1, 2).reshape(len(x), -1, h, w)
        grid = F.avg_pool2d(grid, 2)
    else:
        pooled = bb.forward_head(f, pre_logits=True)
        grid = f
    probs = torch.sigmoid(model.head(pooled).float())
    return grid.flatten(2).transpose(1, 2).float(), probs


def main() -> None:
    sel = json.loads(Path("data/model_a_selected.json").read_text())
    ckpt = torch.load(sel["checkpoint"], map_location="cpu")
    _, Ytr = load_targets("train")
    model = IngredientClassifier(sel["backbone"], Ytr.shape[1], pretrained=False)
    model.load_state_dict(ckpt["model"])
    model = model.cuda().eval().to(memory_format=torch.channels_last)
    mean, std = backbones.norm_stats(model.backbone)
    mean_t = torch.tensor(mean, device="cuda").view(1, 3, 1, 1)
    std_t = torch.tensor(std, device="cuda").view(1, 3, 1, 1)

    meta = {}
    for split in SPLITS:
        imgs = cached_images(split)
        variants = list(FLIPS) if split == "train" else [0]
        feats, probs = None, []
        for v in variants:
            for s in range(0, len(imgs), 64):
                x = torch.from_numpy(np.array(imgs[s:s + 64])).cuda().permute(0, 3, 1, 2).float() / 255
                if FLIPS[v]:
                    x = torch.flip(x, FLIPS[v])
                x = ((x - mean_t) / std_t).contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    tok, p = tokens_and_probs(model, x)
                if feats is None:
                    feats = np.lib.format.open_memmap(CACHE / f"b_feats_{split}.npy", mode="w+", dtype=np.float16,
                                                      shape=(len(variants), len(imgs), *tok.shape[1:]))
                feats[v, s:s + len(x)] = tok.cpu().numpy().astype(np.float16)
                if v == 0:
                    probs.append(p.cpu().numpy())
        feats.flush()
        np.save(CACHE / f"a_probs_{split}.npy", np.concatenate(probs))
        meta[split] = list(feats.shape)
        print(f"{split:<10} tokens {feats.shape}", flush=True)
    T = meta["train"][2]
    grid = (12, 16) if backbones.is_vit(model.backbone) else (10, 14)
    assert grid[0] * grid[1] == T, f"token grid {grid} != {T} tokens"
    (CACHE / "b_feats_meta.json").write_text(json.dumps({"model_a": sel, "shapes": meta, "grid_hw": grid}, indent=1))

    _, Yva = load_targets("val")
    thr = thresholds(Yva, np.load(CACHE / "a_probs_val.npy"))
    Path("data/model_a_thresholds.json").write_text(json.dumps({"thresholds": thr.round(3).tolist()}))
    print(f"thresholds: median {np.median(thr):.2f}, range {thr.min():.2f}-{thr.max():.2f}")


if __name__ == "__main__":
    main()
