"""How much does a naive split inflate the scores? (the DPF-Nutrition question)

DPF-Nutrition and RGB-D Nutrition report ~10.6% mass error with their own random 5:1 split of
Nutrition5k, without grouping incremental scans of the same plate. Our grouped split gives ~20%.
Here the same pool of dishes (our train + val; test stays untouched) is re-split *per dish*,
randomly, 15% held out, and the same recipe is retrained from scratch:

  Model A   convnext_tiny_dinov3, BCE, lr 1e-4, seed 0, 30 epochs (as the grouped seed-0 run)
  Model B   best Optuna config on frozen features, da2_metric and sensor depth, seeds 0-2

Held-out dishes are then split by whether a scan of the same plate is in the training set
("sibling") or not, so the effect is measured inside one run, not only across splits.

Stages (each skips what already exists):
  split    data/splits/{train_rnd,val_rnd}_ids.txt; image/depth caches gathered from train+val
  model_a  runs/leakage/model_a/..., runs/leakage/model_a_selected.json
  prepare  scripts/prepare_model_b.py on the new splits (tag _rnd)
  model_b  runs/leakage/model_b/<depth>_s<seed>/result.json
  report   reports/leakage.md + reports/leakage_runs.csv

    uv run scripts/leakage_experiment.py all
"""

import argparse
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from food_nutrition import metrics as M
from food_nutrition.model_a.data import IMG_HW, cached_images, load_targets, split_ids

SPLITS, CACHE, RUNS, REPORT = Path("data/splits"), Path("data/cache"), Path("runs/leakage"), Path("reports")
VAL_FRAC, SEED = 0.15, 42
DEPTHS = ["da2_metric", "sensor"]
A_RUN = RUNS / "model_a" / "convnext_tiny_dinov3_lr0.0001_s0_bce"


def plates() -> pd.Series:
    return pd.read_csv(SPLITS / "plates.csv").set_index("dish_id").plate_id


def sibling_mask(val: list[str], train: list[str]) -> np.ndarray:
    """True for held-out dishes with a scan of the same physical plate in the training set."""
    p = plates()
    train_plates = set(p.loc[train])
    return np.array([p[d] in train_plates for d in val])


def gather(name: str, parts: dict[str, np.ndarray], order: list[str]) -> None:
    """Cache of split `order` built from the train/val caches (same rows, no recomputation)."""
    path = CACHE / name
    if path.exists():
        return
    row = {d: (s, i) for s in ("train", "val") for i, d in enumerate(split_ids(s))}
    first = parts["train"]
    out = np.lib.format.open_memmap(path.with_suffix(".tmp.npy"), mode="w+", dtype=first.dtype,
                                    shape=(len(order), *first.shape[1:]))
    for k, d in enumerate(order):
        s, i = row[d]
        out[k] = parts[s][i]
    out.flush()
    del out
    path.with_suffix(".tmp.npy").rename(path)


def stage_split() -> None:
    pool = split_ids("train") + split_ids("val")
    rng = np.random.default_rng(SEED)
    val = sorted(rng.choice(pool, int(round(VAL_FRAC * len(pool))), replace=False).tolist())
    vs = set(val)
    train = [d for d in pool if d not in vs]
    for name, ids in (("train_rnd", train), ("val_rnd", val)):
        path = SPLITS / f"{name}_ids.txt"
        if not path.exists():
            path.write_text("\n".join(ids) + "\n")
    train, val = split_ids("train_rnd"), split_ids("val_rnd")
    h, w = IMG_HW
    for name, ids in (("train_rnd", train), ("val_rnd", val)):
        gather(f"{name}_{h}x{w}.npy", {s: cached_images(s) for s in ("train", "val")}, ids)
        for src in DEPTHS:
            gather(f"depth_{src}_{name}.npy",
                   {s: np.load(CACHE / f"depth_{src}_{s}.npy", mmap_mode="r") for s in ("train", "val")}, ids)
    sib = sibling_mask(val, train)
    print(f"train_rnd {len(train)}, val_rnd {len(val)}; val dishes with a same-plate scan in train: "
          f"{sib.sum()} ({sib.mean():.0%})", flush=True)


def stage_model_a() -> None:
    sel_path = RUNS / "model_a_selected.json"
    if sel_path.exists():
        return
    if not (A_RUN / "summary.json").exists():
        subprocess.run([sys.executable, "scripts/train_model_a.py", "--backbone", "convnext_tiny_dinov3",
                        "--lr", "1e-4", "--seed", "0", "--loss", "bce", "--train-split", "train_rnd",
                        "--val-split", "val_rnd", "--out", str(RUNS / "model_a")], check=True)
    s = json.loads((A_RUN / "summary.json").read_text())
    sel = {"backbone": "convnext_tiny_dinov3", "loss": "bce", "lr": 1e-4, "mean_val_map": s["val_map"],
           "checkpoint": str(A_RUN / "best.pt"), "split": "train_rnd / val_rnd"}
    sel_path.write_text(json.dumps(sel, indent=1))


def stage_prepare() -> None:
    if (CACHE / "b_feats_meta_rnd.json").exists():
        return
    subprocess.run([sys.executable, "scripts/prepare_model_b.py", "--selected", str(RUNS / "model_a_selected.json"),
                    "--splits", "train_rnd", "val_rnd", "--val-split", "val_rnd", "--tag", "_rnd"], check=True)


def subset_metrics(prefix: str, g: np.ndarray, dens: np.ndarray, totals: np.ndarray, sib: np.ndarray) -> dict:
    from food_nutrition.model_b.train import dish_metrics

    out = {}
    for name, m in (("all", np.ones_like(sib)), ("sibling", sib), ("no_sibling", ~sib)):
        r = dish_metrics(g[m], dens[m], totals[m])
        out |= {f"{prefix}/{name}/{k}": r[k] for k in ("mass_pmae", "kcal_pmae", "objective")}
    return out


def stage_model_b() -> None:
    import torch

    from food_nutrition.model_b.data import build_targets, depth_stats, hidden_density, load_split, predicted_queries
    from food_nutrition.model_b.train import Config, deploy_density, fit, make_model, predict

    best = json.loads(Path("runs/model_b/best_params.json").read_text())
    base = Config(**best["config"])
    grid = tuple(json.loads((CACHE / "b_feats_meta_rnd.json").read_text())["grid_hw"])
    thr = np.array(json.loads(Path("data/model_a_thresholds_rnd.json").read_text())["thresholds"])
    t_tr, t_va = build_targets("train_rnd"), build_targets("val_rnd")
    sib = sibling_mask(t_va.dish_ids, t_tr.dish_ids)
    q_pred, dens_pred = predicted_queries(np.load(CACHE / "a_probs_val_rnd.npy"), thr, t_va, t_tr, Q=32)
    dens_true = deploy_density(t_va, hidden_density(t_tr))
    for src in DEPTHS:
        norm = depth_stats(src)
        tr = load_split("train_rnd", src, True, t_tr, norm)
        va = load_split("val_rnd", src, False, t_va, norm)
        for seed in (0, 1, 2):
            out = RUNS / "model_b" / f"{src}_s{seed}"
            if (out / "result.json").exists():
                continue
            cfg = dataclasses.replace(base, depth_source=src, seed=seed)
            b, state, hist = fit(cfg, tr, va, grid)
            model = make_model(cfg, t_tr.hidden_idx + 1, tr.feats.shape[-1], grid).cuda()
            model.load_state_dict(state)
            row = {"depth": src, "seed": seed, "best_epoch": b["epoch"],
                   **subset_metrics("true_q", predict(model, va, "cuda"), dens_true, t_va.dish_totals, sib),
                   **subset_metrics("pred_q", predict(model, va, "cuda", q_override=q_pred), dens_pred,
                                    t_va.dish_totals, sib)}
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"model": state, "config": dataclasses.asdict(cfg), "grid_hw": grid}, out / "best.pt")
            pd.DataFrame(hist).to_csv(out / "log.csv", index=False)
            (out / "result.json").write_text(json.dumps(row, indent=1))
            print(f"{src}_s{seed}: true-q mass {row['true_q/all/mass_pmae']:.3f} "
                  f"(sibling {row['true_q/sibling/mass_pmae']:.3f}, none {row['true_q/no_sibling/mass_pmae']:.3f}) | "
                  f"pred-q mass {row['pred_q/all/mass_pmae']:.3f} kcal {row['pred_q/all/kcal_pmae']:.3f}", flush=True)


def stage_report() -> None:
    train, val = split_ids("train_rnd"), split_ids("val_rnd")
    sib = sibling_mask(val, train)
    df = pd.DataFrame([json.loads(p.read_text()) for p in sorted((RUNS / "model_b").glob("*/result.json"))])
    df.to_csv(REPORT / "leakage_runs.csv", index=False)
    grouped = pd.read_csv(REPORT / "model_b/final_runs.csv")

    # Model A: grouped seed-0 run vs random-split run, plus mAP on each val subset
    _, Y = load_targets("val_rnd")
    P = np.load(CACHE / "a_probs_val_rnd.npy")
    a_grouped = json.loads(Path("runs/model_a/convnext_tiny_dinov3_lr0.0001_s0_bce/summary.json").read_text())
    a_rows = [("grouped split (val)", a_grouped["val_map"]), ("random split, all val_rnd", M.map_macro(Y, P)),
              ("random split, with sibling", M.map_macro(Y[sib], P[sib])),
              ("random split, no sibling", M.map_macro(Y[~sib], P[~sib]))]

    rows = []
    for src in DEPTHS:
        g = grouped[grouped.depth == src]
        r = df[df.depth == src]
        for q, label in (("true_q", "Model B alone"), ("pred_q", "whole system")):
            line = {"depth": src, "queries": label}
            line["grouped split"] = " / ".join(f"{g[f'{q}/{n}_pmae'].mean():.1%}" for n in ("mass", "kcal"))
            for sub in ("all", "sibling", "no_sibling"):
                line[f"random: {sub}"] = " / ".join(f"{r[f'{q}/{sub}/{n}_pmae'].mean():.1%}" for n in ("mass", "kcal"))
            rows.append(line)
    lines = [
        "# Leakage experiment: grouped vs naive random split (val, test untouched)", "",
        "Same pool of dishes (our train + val), same recipe, retrained from scratch. Random split: 15% of dishes",
        f"held out per dish, seed {SEED}. **{sib.sum()} of {len(sib)} held-out dishes ({sib.mean():.0%}) have a scan",
        "of the same physical plate in the training set** (\"sibling\"); the grouped split has none by construction.", "",
        "## Model B: %MAE mass / kcal, mean of 3 seeds", "",
        "Whole system = Model A's predicted ingredients as queries (`other` from the user's answer).", "",
        pd.DataFrame(rows).to_markdown(index=False), "",
        "## Model A: val mAP", "",
        pd.DataFrame(a_rows, columns=["", "mAP"]).round(3).to_markdown(index=False), "",
        "References (other splits, not directly comparable): DPF-Nutrition 10.6% / 14.7%; RGB-D Nutrition",
        "(Shao 2023) 10.8% / 15.0%; Thames 2021 depth as 4th channel 18.9% / 18.8%, volume scalar 13.7% / 16.5%.", "",
    ]
    (REPORT / "leakage.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    stages = ["split", "model_a", "prepare", "model_b", "report"]
    ap.add_argument("stage", choices=stages + ["all"])
    stage = ap.parse_args().stage
    for s in stages:
        if stage in (s, "all"):
            globals()[f"stage_{s}"]()


if __name__ == "__main__":
    main()
