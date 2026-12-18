"""Model B with name queries trained on Nutrition5k + Smart24Food Atlas together (plan v2, step 3).

Tokens from the *pretrained* ConvNeXt-T DINOv3 (cached by prepare_model_b.py --pretrained), no depth,
best Optuna config. Atlas foods are split by food: 15% of them (train_atlas / val_atlas) are never
trained on in the evaluation runs, so the atlas numbers are for Argentine foods the model never saw.

  eval      Nutrition5k train + atlas train; epoch picked on Nutrition5k val + atlas held-out (seeds 0, 1)
  n5k_only  Nutrition5k train only, same selection on Nutrition5k val (reference: no Argentine data)
  final     everything: Nutrition5k train + all atlas photos; epoch picked on Nutrition5k val (seed 0)
  report    reports/model_b/combined.md

    uv run scripts/train_combined.py all
-> runs/combined/<run>/{log.csv, result.json, val_*.npy}, runs/combined/final_s0/{best.pt, names.csv}
"""

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from food_nutrition import atlas
from food_nutrition.model_b import combined as C
from food_nutrition.model_b.data import hidden_density, load_split
from food_nutrition.model_b.text_queries import build_text_targets
from food_nutrition.model_b.train import Config, deploy_density, dish_metrics, fit, make_model, predict

RUNS, REPORT = Path("runs/combined"), Path("reports/model_b")
FEATS = "_pt"


def config(seed: int) -> Config:
    best = json.loads(Path("runs/model_b/best_params.json").read_text())
    return dataclasses.replace(Config(**best["config"]), depth_source=None, seed=seed)


def width() -> int:
    return max(build_text_targets(s).q_idx.shape[1] for s in ("train", "val"))


def datasets():
    Q = width()
    ds = lambda split, t, train: load_split(split, None, train, t, None, FEATS)
    n5k_tr = ds("train", C.n5k_targets("train", Q), True)
    n5k_va = ds("val", C.n5k_targets("val", Q), False)
    at_tr = ds("train_atlas", C.atlas_targets("train_atlas", Q), True)
    at_va = ds("val_atlas", C.atlas_targets("val_atlas", Q), False)
    return n5k_tr, n5k_va, at_tr, at_va


def run(name: str, train_parts, select_parts, eval_sets: dict, seed: int, save_model: bool = False) -> None:
    out = RUNS / f"{name}_s{seed}"
    if (out / "result.json").exists():
        return
    T = C.text_table_tensor()
    tr = C.ConcatPortionDataset(train_parts)
    sel = C.ConcatPortionDataset(select_parts)
    cfg = config(seed)
    b, state, hist = fit(cfg, tr, sel, tuple(json.loads(Path("data/cache/b_feats_meta_pt.json").read_text())["grid_hw"]),
                         query_text=T)
    model = make_model(cfg, 0, tr.feats.shape[-1], (10, 14), T).cuda()
    model.load_state_dict(state)
    out.mkdir(parents=True, exist_ok=True)
    for key, ds in eval_sets.items():
        np.save(out / f"val_{key}.npy", predict(model, ds, "cuda"))
    pd.DataFrame(hist).to_csv(out / "log.csv", index=False)
    if save_model:
        torch.save({"model": state, "config": dataclasses.asdict(cfg), "grid_hw": (10, 14), "text_table": "data/cache/text_siglip2_n5k_atlas.npy",
                    "train": [p.t.dish_ids[0] for p in train_parts]}, out / "best.pt")
        C.names_frame().to_csv(out / "names.csv", index=False)
    (out / "result.json").write_text(json.dumps({"run": name, "seed": seed, "best_epoch": b["epoch"],
                                                 "train_size": len(tr)}, indent=1))
    print(f"{name}_s{seed}: best epoch {b['epoch']}, {len(tr)} training samples", flush=True)


def stage_runs() -> None:
    n5k_tr, n5k_va, at_tr, at_va = datasets()
    evals = {"n5k": n5k_va, "atlas": at_va}
    for seed in (0, 1):
        run("eval", [n5k_tr, at_tr], [n5k_va, at_va], evals, seed)
        run("n5k_only", [n5k_tr], [n5k_va], evals, seed)
    # final model: every atlas photo; the held-out ones get a single (unflipped) variant
    run("final", [n5k_tr, at_tr, at_va], [n5k_va], {"n5k": n5k_va}, 0, save_model=True)


def atlas_metrics(g: np.ndarray, t) -> dict:
    pred, true = g[:, 0], t.grams[:, 0]
    kcal = t.density[:, 0, 0]
    ape = np.abs(pred - true) / true
    p = atlas.portions().set_index("image").loc[t.dish_ids]
    series = pd.DataFrame({"s": p.series.to_numpy(), "pred": pred, "true": true})
    rho = [spearmanr(d.true, d.pred)[0] for _, d in series.groupby("s") if d.true.nunique() >= 3]
    return {"grams_pmae": float(np.abs(pred - true).sum() / true.sum()),
            "kcal_pmae": float((np.abs(pred - true) * kcal).sum() / (true * kcal).sum()),
            "median_ape": float(np.median(ape)), "within_25pct": float((ape <= 0.25).mean()),
            "series_spearman": float(np.nanmean(rho)), "n_series": len(rho)}


def stage_report() -> None:
    Q = width()
    t_tr, t_va = C.n5k_targets("train", Q), C.n5k_targets("val", Q)
    dens = deploy_density(t_va, hidden_density(t_tr))
    t_at = C.atlas_targets("val_atlas", Q)
    rows = []
    for d in sorted(RUNS.glob("*/result.json")):
        r = json.loads(d.read_text())
        out = d.parent
        row = {"run": r["run"], "seed": r["seed"], "best_epoch": r["best_epoch"], "train_size": r["train_size"]}
        m = dish_metrics(np.load(out / "val_n5k.npy"), dens, t_va.dish_totals)
        row |= {"n5k mass": m["mass_pmae"], "n5k kcal": m["kcal_pmae"]}
        if (out / "val_atlas.npy").exists():
            row |= {f"atlas {k}": v for k, v in atlas_metrics(np.load(out / "val_atlas.npy"), t_at).items()}
        rows.append(row)
    df = pd.DataFrame(rows)
    REPORT.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORT / "combined_runs.csv", index=False)
    agg = df.groupby("run").mean(numeric_only=True).drop(columns=["seed"])
    held = atlas.portions().set_index("image").loc[t_at.dish_ids]
    lines = [
        "# Model B with name queries on Nutrition5k + Smart24Food Atlas (val)", "",
        "Pretrained (not fine-tuned) ConvNeXt-T DINOv3 tokens, no depth, best Optuna config, SigLIP 2 name",
        f"queries. Atlas split by food: {held.food_id.nunique()} foods ({len(held)} photos) held out of every",
        "evaluation run, so atlas numbers are for Argentine foods never seen in training.", "",
        "- `n5k_only`: trained on Nutrition5k only (no Argentine data).",
        "- `eval`: Nutrition5k + atlas (held-out foods excluded). Mean of seeds 0 and 1.",
        "- `final`: Nutrition5k + every atlas photo (no atlas held out, so only its Nutrition5k numbers mean anything).", "",
        "Columns: Nutrition5k val dish %MAE (true ingredient list as queries); atlas held-out per-photo grams",
        "%MAE, kcal %MAE, median absolute % error, share of photos within ±25%, and the mean Spearman",
        "correlation between predicted and true grams inside each portion series (does more food give more grams?).", "",
        agg.round(4).to_markdown(), "",
        "Held-out atlas foods: " + "; ".join(sorted(held.food.unique())[:40]) + " …", "",
    ]
    (REPORT / "combined.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["runs", "report", "all"])
    stage = ap.parse_args().stage
    if stage in ("runs", "all"):
        stage_runs()
    if stage in ("report", "all"):
        stage_report()


if __name__ == "__main__":
    main()
