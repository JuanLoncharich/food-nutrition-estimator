"""Integrity of the overhead RGB-D imagery vs the metadata.

Checks
  - dishes with metadata but no overhead folder / missing rgb or depth file
  - overhead folders with no metadata row
  - images that fail to decode, or have unexpected size/mode
  - depth maps that are empty (all zeros) or mostly invalid
  - exact duplicate images (same MD5 in the bucket manifest)

Outputs
  data/processed/overhead_index.parquet  one row per dish with overhead imagery + stats
  reports/integrity.md
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

RAW = Path("data/raw/nutrition5k")
OVERHEAD = RAW / "imagery/realsense_overhead"
OUT = Path("data/processed")
REPORT = Path("reports/integrity.md")
DEPTH_UNITS_PER_M = 10_000  # README: 1 m = 10,000 units, clipped at 4,000 (0.4 m)


def inspect(dish_dir: Path) -> dict:
    row = {"dish_id": dish_dir.name, "error": None}
    for kind in ("rgb", "depth_raw", "depth_color"):
        row[f"has_{kind}"] = (dish_dir / f"{kind}.png").exists()
    try:
        if row["has_rgb"]:
            with Image.open(dish_dir / "rgb.png") as im:
                im.load()  # full decode, catches truncated files
                row.update(rgb_w=im.width, rgb_h=im.height, rgb_mode=im.mode)
                rgb = np.asarray(im)
                row["rgb_std"] = float(rgb.std())  # ~0 means a blank/black frame
        if row["has_depth_raw"]:
            with Image.open(dish_dir / "depth_raw.png") as im:
                im.load()
                d = np.asarray(im)
                row.update(depth_w=im.width, depth_h=im.height, depth_mode=im.mode, depth_dtype=str(d.dtype))
                valid = d[d > 0]
                row["depth_zero_frac"] = float((d == 0).mean())
                row["depth_min_m"] = float(valid.min()) / DEPTH_UNITS_PER_M if valid.size else np.nan
                row["depth_median_m"] = float(np.median(valid)) / DEPTH_UNITS_PER_M if valid.size else np.nan
                row["depth_max_m"] = float(valid.max()) / DEPTH_UNITS_PER_M if valid.size else np.nan
    except Exception as e:  # anything PIL can't read is "broken"
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def main() -> None:
    dishes = pd.read_parquet(OUT / "dishes.parquet")
    dirs = sorted(p for p in OVERHEAD.iterdir() if p.is_dir())
    with ProcessPoolExecutor() as pool:
        idx = pd.DataFrame(pool.map(inspect, dirs, chunksize=32))

    meta_ids, img_ids = set(dishes.dish_id), set(idx.dish_id)
    no_image = dishes[~dishes.dish_id.isin(img_ids)]
    no_meta = sorted(img_ids - meta_ids)
    missing_file = idx[~(idx.has_rgb & idx.has_depth_raw)]
    broken = idx[idx.error.notna()]
    blank_rgb = idx[idx.rgb_std < 5]
    empty_depth = idx[idx.depth_zero_frac >= 0.99]
    sizes = idx.groupby(["rgb_w", "rgb_h", "rgb_mode", "depth_w", "depth_h", "depth_dtype"],
                        dropna=False).size().rename("dishes").reset_index()

    # Exact duplicates via the MD5 that the bucket listing gave us.
    manifest = pd.DataFrame(json.loads((RAW / "manifest.json").read_text()))
    m = manifest[manifest.name.str.contains("realsense_overhead/") & manifest.name.str.endswith("/rgb.png")]
    m = m.assign(dish_id=m.name.str.split("/").str[-2])
    dup_md5 = m[m.duplicated("md5Hash", keep=False)].sort_values("md5Hash")

    split_dir = RAW / "dish_ids/splits"
    split_ids = {s: set(Path(split_dir / f"depth_{s}_ids.txt").read_text().split()) for s in ("train", "test")}
    usable = img_ids & meta_ids
    split_lines = []
    for s, ids in split_ids.items():
        split_lines.append(
            f"- official depth_{s}: {len(ids)} ids; with metadata {len(ids & meta_ids)}, "
            f"with overhead imagery {len(ids & img_ids)}, broken {len(ids & set(broken.dish_id))}")
    outside = usable - split_ids["train"] - split_ids["test"]
    cafe_out = dishes[dishes.dish_id.isin(outside)].cafe.value_counts().to_dict()

    lines = [
        "# Integrity check (overhead RGB-D)", "",
        f"- dishes with metadata: {len(meta_ids)}",
        f"- overhead folders: {len(img_ids)}",
        f"- dishes with both: {len(usable)}",
        f"- metadata but no overhead folder: {len(no_image)} "
        f"(cafe1 {sum(no_image.cafe == 1)}, cafe2 {sum(no_image.cafe == 2)}). Expected: the README says "
        "overhead RGB-D exists only 'when available'.",
        f"- overhead folder but no metadata: {len(no_meta)} {no_meta[:10]}",
        f"- folders missing rgb.png or depth_raw.png: {len(missing_file)} {missing_file.dish_id.tolist()[:10]}",
        f"- images that fail to decode: {len(broken)} {broken[['dish_id', 'error']].values.tolist()[:10]}",
        f"- near-blank RGB (pixel std < 5): {len(blank_rgb)} {blank_rgb.dish_id.tolist()[:10]}",
        f"- depth maps >= 99% zeros: {len(empty_depth)} {empty_depth.dish_id.tolist()[:10]}",
        f"- exact duplicate rgb.png (same MD5): {len(dup_md5)} files"
        + (f" {dup_md5.dish_id.tolist()[:10]}" if len(dup_md5) else ""),
        "", "## Image formats", "", sizes.to_markdown(index=False), "",
        "## Depth statistics (metres, valid pixels only)", "",
        idx[["depth_zero_frac", "depth_min_m", "depth_median_m", "depth_max_m"]].describe().round(3).to_markdown(),
        "", "## Official depth splits vs what we have", "", *split_lines,
        f"- usable dishes in neither depth split: {len(outside)} (by cafe: {cafe_out})",
    ]
    idx.to_parquet(OUT / "overhead_index.parquet", index=False)
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
