"""Download the parts of Nutrition5k we need (overhead RGB-D, metadata, split ids).

Paths come from the official README + a listing of the public bucket
(gs://nutrition5k_dataset). We skip `imagery/side_angles/` (videos, ~180 GB).

Resumable: each file is written to `<name>.part` and renamed when complete, and on
re-run any file whose size and MD5 match the bucket listing is skipped.
Uses only the standard library and the public GCS JSON/HTTPS endpoints (no gsutil).

    uv run scripts/download_nutrition5k.py            # download / resume
    uv run scripts/download_nutrition5k.py --verify   # also re-hash existing files
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET = "nutrition5k_dataset"
ROOT = "nutrition5k_dataset/"
PREFIXES = [
    "metadata/",  # dish_metadata_cafe{1,2}.csv, ingredients_metadata.csv
    "dish_ids/",  # splits/{depth,rgb}_{train,test}_ids.txt + per-cafe id lists
    "imagery/realsense_overhead/",  # dish_*/{rgb,depth_raw,depth_color}.png
]
LIST_URL = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
FILE_URL = f"https://storage.googleapis.com/{BUCKET}/"


def list_objects(prefix: str) -> list[dict]:
    """All objects under ROOT+prefix (handles pagination)."""
    items, token = [], None
    while True:
        q = {"prefix": ROOT + prefix, "fields": "items(name,size,md5Hash),nextPageToken"}
        if token:
            q["pageToken"] = token
        with urllib.request.urlopen(f"{LIST_URL}?{urllib.parse.urlencode(q)}", timeout=60) as r:
            page = json.load(r)
        items += [i for i in page.get("items", []) if not i["name"].endswith("/")]
        token = page.get("nextPageToken")
        if not token:
            return items


def md5_b64(path: Path) -> str:
    """MD5 in the same encoding GCS uses (base64 of the raw digest)."""
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def is_done(path: Path, obj: dict, verify: bool) -> bool:
    if not path.exists() or path.stat().st_size != int(obj["size"]):
        return False
    return not verify or md5_b64(path) == obj["md5Hash"]


def download(obj: dict, out_dir: Path, verify: bool, retries: int = 5) -> str:
    rel = obj["name"][len(ROOT):]
    dest = out_dir / rel
    if is_done(dest, obj, verify):
        return "skipped"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    url = FILE_URL + urllib.parse.quote(obj["name"])
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as f:
                while chunk := r.read(1 << 16):
                    f.write(chunk)
            if md5_b64(tmp) != obj["md5Hash"]:
                raise IOError(f"MD5 mismatch for {rel}")
            tmp.replace(dest)  # atomic: a file is either complete or absent
            return "downloaded"
        except Exception as e:  # network hiccup or bad hash: back off and retry
            if attempt == retries - 1:
                return f"FAILED: {rel}: {e}"
            time.sleep(2**attempt)
    return "unreachable"


def human(n: float) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/raw/nutrition5k"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--verify", action="store_true", help="re-hash files that already exist")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    objects = []
    for p in PREFIXES:
        found = list_objects(p)
        print(f"{p:<32} {len(found):>6} files  {human(sum(int(o['size']) for o in found))}")
        objects += found
    (args.out / "manifest.json").write_text(json.dumps(objects, indent=1))
    print(f"total: {len(objects)} files, {human(sum(int(o['size']) for o in objects))}")

    counts: dict[str, int] = {}
    failures = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(download, o, args.out, args.verify) for o in objects]
        for i, fut in enumerate(as_completed(futures), 1):
            status = fut.result()
            key = "failed" if status.startswith("FAILED") else status
            counts[key] = counts.get(key, 0) + 1
            if key == "failed":
                failures.append(status)
            if i % 1000 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)} {counts}", flush=True)

    on_disk = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    print(f"\nresult: {counts}")
    print(f"size on disk ({args.out}): {human(on_disk)}")
    for f in failures:
        print(f)
    if failures:
        raise SystemExit(f"{len(failures)} files failed; re-run to resume.")


if __name__ == "__main__":
    main()
