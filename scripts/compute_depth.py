"""Depth maps for Model B, cached at half the Model A input resolution (168x224, same 4:3).

Sources
  da2_rel     Depth Anything V2 Small, relative (inverse depth, no scale). Normalised per image
              to [0, 1] with the 1st/99th percentiles. Larger = closer to the camera.
  da2_metric  Depth Anything V2 Metric-Indoor Small, metres.
  sensor      RealSense depth_raw.png, metres (the "ceiling" experiment: unavailable for phone
              photos). Downsampled averaging valid pixels only; > 0.6 m marked invalid (0),
              since the table is at ~0.4 m and larger values are sensor noise.

Small models: Apache-2.0 (the Base/Large checkpoints are CC-BY-NC).

    uv run scripts/compute_depth.py [--sources ...] [--splits ...]
-> data/cache/depth_<source>_<split>.npy  float16 (N, 168, 224), row order = split ids
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from food_nutrition.model_a.data import IMG_HW, OVERHEAD, split_ids

DEPTH_HW = (IMG_HW[0] // 2, IMG_HW[1] // 2)
HF_IDS = {"da2_rel": "depth-anything/Depth-Anything-V2-Small-hf",
          "da2_metric": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"}
SENSOR_MAX_M = 0.6
CACHE = Path("data/cache")


def sensor_depth(dish_id: str) -> np.ndarray:
    d = np.asarray(Image.open(OVERHEAD / dish_id / "depth_raw.png")).astype(np.float32) / 10_000
    valid = (d > 0) & (d <= SENSOR_MAX_M)
    t = torch.from_numpy(np.where(valid, d, 0))[None, None]
    v = torch.from_numpy(valid.astype(np.float32))[None, None]
    num, den = F.interpolate(t, DEPTH_HW, mode="area"), F.interpolate(v, DEPTH_HW, mode="area")
    out = torch.where(den > 0.5, num / den.clamp(min=1e-6), torch.zeros_like(num))  # mostly-valid cells only
    return out[0, 0].numpy()


@torch.inference_mode()
def da2_depth(source: str, ids: list[str], batch_size: int = 16) -> np.ndarray:
    proc = AutoImageProcessor.from_pretrained(HF_IDS[source])
    model = AutoModelForDepthEstimation.from_pretrained(HF_IDS[source]).cuda().eval()
    out = np.zeros((len(ids), *DEPTH_HW), dtype=np.float16)
    for s in range(0, len(ids), batch_size):
        imgs = [Image.open(OVERHEAD / d / "rgb.png").convert("RGB") for d in ids[s:s + batch_size]]
        inputs = proc(images=imgs, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(**inputs).predicted_depth.float()
        pred = F.interpolate(pred[:, None], DEPTH_HW, mode="bilinear", align_corners=False)[:, 0]
        if source == "da2_rel":
            lo = torch.quantile(pred.flatten(1), 0.01, dim=1)[:, None, None]
            hi = torch.quantile(pred.flatten(1), 0.99, dim=1)[:, None, None]
            pred = ((pred - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1)
        out[s:s + len(imgs)] = pred.cpu().numpy().astype(np.float16)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["sensor", "da2_rel", "da2_metric"])
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test", "test_cafe2"])
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    for source in args.sources:
        for split in args.splits:
            path = CACHE / f"depth_{source}_{split}.npy"
            if path.exists():
                continue
            ids, t0 = split_ids(split), time.time()
            arr = (np.stack([sensor_depth(d) for d in ids]).astype(np.float16) if source == "sensor"
                   else da2_depth(source, ids))
            np.save(path, arr)
            nz = arr[arr > 0].astype(np.float32)
            print(f"{source:<10} {split:<10} {arr.shape} {time.time() - t0:.0f}s  "
                  f"valid {np.mean(arr > 0):.1%}  p5/p50/p95 {np.percentile(nz, [5, 50, 95]).round(3)}", flush=True)


if __name__ == "__main__":
    main()
