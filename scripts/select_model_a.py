"""Pick the Model A configuration by a fixed rule: highest *mean* val mAP over its 3 seeds.

    uv run scripts/select_model_a.py --bce-only   # prints the winning backbone among BCE runs
    uv run scripts/select_model_a.py              # all losses; writes data/model_a_selected.json

Within the winning configuration, the seed with the best val mAP provides the checkpoint that
Model B builds on (a choice of weights to *use*, not a number to report).
"""

import argparse
import json
from pathlib import Path

import pandas as pd

RUNS = Path("runs/model_a")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bce-only", action="store_true")
    args = ap.parse_args()
    rows = []
    for s in RUNS.glob("*/summary.json"):
        j = json.loads(s.read_text())
        a = j["args"]
        rows.append({"run": s.parent.name, "backbone": a["backbone"], "loss": a["loss"], "lr": a["lr"],
                     "seed": a["seed"], "val_map": j["val_map"], "has_ckpt": (s.parent / "best.pt").exists()})
    df = pd.DataFrame(rows)
    if args.bce_only:
        df = df[df.loss == "bce"]
    cfg = df.groupby(["backbone", "loss", "lr"]).agg(seeds=("seed", "nunique"), mean_map=("val_map", "mean"),
                                                     sd_map=("val_map", "std")).reset_index()
    cfg = cfg[cfg.seeds >= 3].sort_values("mean_map", ascending=False)
    if cfg.empty:
        raise SystemExit("no configuration with 3 seeds yet")
    win = cfg.iloc[0]
    if args.bce_only:
        print(win.backbone)
        return
    runs = df[(df.backbone == win.backbone) & (df.loss == win.loss) & (df.lr == win.lr) & df.has_ckpt]
    best_run = runs.sort_values("val_map", ascending=False).iloc[0]
    out = {"backbone": win.backbone, "loss": win.loss, "lr": float(win.lr), "mean_val_map": float(win.mean_map),
           "sd_val_map": float(win.sd_map), "checkpoint": str(RUNS / best_run.run / "best.pt"),
           "checkpoint_val_map": float(best_run.val_map), "ranking": cfg.round(4).to_dict("records")}
    Path("data/model_a_selected.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
