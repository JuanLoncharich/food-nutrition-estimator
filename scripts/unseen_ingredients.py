"""Can Model B weigh a food it never saw, asked for only by its name? (plan v2, step 1)

Model B with text queries (SigLIP 2 name embeddings, see model_b/text_queries.py) on tokens of the
*pretrained* backbone: the fine-tuned Model A has seen the labels of every ingredient, which
would leak the held-out ones into the features.

Ingredients visible in >= 10 train dishes are shuffled (seed 0) into 3 disjoint folds of 25.
For each fold, the fold's ingredients are dropped from the training targets (the model is never
asked about them; the food stays in the photos) and from the val set used to pick the epoch.
Then on the full val set, each held-out ingredient is asked for:
  - by its name                         (does the name carry over?)
  - as GENERIC "food"                   (the same model without the name)
and compared with
  - the control model, trained with every ingredient (upper bound: it has seen them)
  - a constant: the median grams of a visible ingredient in train (no model at all)

    uv run scripts/unseen_ingredients.py all
-> runs/unseen/<run>/{val_grams.npy, val_grams_generic.npy, log.csv, result.json},
   reports/unseen_ingredients.md, reports/unseen_ingredients.csv
"""

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from food_nutrition.model_b.data import hidden_density, load_split
from food_nutrition.model_b.text_queries import build_text_targets, generic_idx, text_embeddings, vocab
from food_nutrition.model_b.train import Config, deploy_density, dish_metrics, fit, make_model, predict

RUNS, REPORT = Path("runs/unseen"), Path("reports")
MIN_TRAIN_DISHES, N_FOLDS, FOLD_SIZE, SEEDS = 10, 3, 25, (0, 1)
FEATS = "_pt"


def folds() -> list[frozenset[int]]:
    t = build_text_targets("train")
    cand = []
    for q in np.unique(t.q_idx):
        if 0 <= q < generic_idx() and (t.q_idx == q).any(1).sum() >= MIN_TRAIN_DISHES:
            cand.append(int(q))
    order = np.random.default_rng(0).permutation(cand)
    return [frozenset(int(q) for q in order[k * FOLD_SIZE:(k + 1) * FOLD_SIZE]) for k in range(N_FOLDS)]


def selection_targets(held: frozenset[int]):
    """Val targets used to pick the epoch: held-out queries removed AND their grams/nutrients
    subtracted from the dish totals. Otherwise the true totals still contain food the model is
    never asked about, and the selection rewards epochs that inflate the other queries."""
    full, t = build_text_targets("val"), build_text_targets("val", held)
    h = np.isin(full.q_idx, list(held))
    g = np.where(h, full.grams, 0.0)
    removed = np.concatenate([g.sum(1, keepdims=True), (g[..., None] * full.density).sum(1)], axis=1)
    return dataclasses.replace(t, dish_totals=(full.dish_totals - removed).astype(np.float32))


def stage_runs() -> None:
    best = json.loads(Path("runs/model_b/best_params.json").read_text())
    base = dataclasses.replace(Config(**best["config"]), depth_source=None)
    grid = tuple(json.loads(Path("data/cache/b_feats_meta_pt.json").read_text())["grid_hw"])
    T = torch.from_numpy(text_embeddings())
    va_full = load_split("val", None, False, build_text_targets("val"), None, FEATS)
    for k, held in [(None, frozenset())] + list(enumerate(folds())):
        name = "control" if k is None else f"fold{k}"
        tr = load_split("train", None, True, build_text_targets("train", held), None, FEATS)
        va_sel = load_split("val", None, False, selection_targets(held), None, FEATS)
        for seed in SEEDS:
            out = RUNS / f"{name}_s{seed}"
            if (out / "result.json").exists():
                continue
            cfg = dataclasses.replace(base, seed=seed)
            b, state, hist = fit(cfg, tr, va_sel, grid, query_text=T)
            model = make_model(cfg, 0, tr.feats.shape[-1], grid, T).cuda()
            model.load_state_dict(state)
            q = va_full.t.q_idx
            q_gen = np.where(np.isin(q, list(held)), generic_idx(), q)
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "val_grams.npy", predict(model, va_full, "cuda"))
            np.save(out / "val_grams_generic.npy", predict(model, va_full, "cuda", q_override=q_gen))
            pd.DataFrame(hist).to_csv(out / "log.csv", index=False)
            (out / "result.json").write_text(json.dumps({"run": name, "seed": seed, "held_out": sorted(held),
                                                         "best_epoch": b["epoch"], "val_sel": b}, indent=1))
            print(f"{name}_s{seed}: best epoch {b['epoch']}, val (held-out removed) mass "
                  f"{b['mass_pmae']:.3f} kcal {b['kcal_pmae']:.3f}", flush=True)


def ingr_err(pred: np.ndarray, true: np.ndarray, kcal_per_g: np.ndarray) -> dict:
    """Per-ingredient error: grams %MAE (sum |err| / sum truth) and the same in kcal."""
    return {"n": int(len(true)), "grams_pmae": float(np.abs(pred - true).sum() / true.sum()),
            "kcal_pmae": float((np.abs(pred - true) * kcal_per_g).sum() / (true * kcal_per_g).sum())}


def stage_report() -> None:
    t_va, t_tr = build_text_targets("val"), build_text_targets("train")
    names = vocab().name
    dens = deploy_density(t_va, hidden_density(t_tr))
    q, g_true, kcal_g = t_va.q_idx, t_va.grams, t_va.density[..., 0]
    rows, per_ingr = [], []
    for k, held in enumerate(folds()):
        h = np.isin(q, list(held))
        seen = (q >= 0) & (q < generic_idx()) & ~h
        dishes = h.any(1)
        t_fold = build_text_targets("train", held)
        vis = (t_fold.q_idx >= 0) & (t_fold.q_idx < generic_idx())
        const = float(np.median(t_fold.grams[vis]))
        for seed in SEEDS:
            ctrl = np.load(RUNS / f"control_s{seed}" / "val_grams.npy")
            run = RUNS / f"fold{k}_s{seed}"
            g_name, g_gen = np.load(run / "val_grams.npy"), np.load(run / "val_grams_generic.npy")
            r = {"fold": k, "seed": seed, "held_ingredients": len(held), "held_queries_val": int(h.sum()),
                 "dishes_with_held": int(dishes.sum())}
            for label, g in (("control", ctrl), ("name", g_name), ("generic", g_gen)):
                e = ingr_err(g[h], g_true[h], kcal_g[h])
                r |= {f"unseen/{label}/grams_pmae": e["grams_pmae"], f"unseen/{label}/kcal_pmae": e["kcal_pmae"]}
                d = dish_metrics(g[dishes], dens[dishes], t_va.dish_totals[dishes])
                r |= {f"dish/{label}/mass_pmae": d["mass_pmae"], f"dish/{label}/kcal_pmae": d["kcal_pmae"]}
            e = ingr_err(np.full(h.sum(), const), g_true[h], kcal_g[h])
            r |= {"unseen/constant/grams_pmae": e["grams_pmae"], "unseen/constant/kcal_pmae": e["kcal_pmae"]}
            for label, g in (("control", ctrl), ("name", g_name)):
                r[f"seen/{label}/grams_pmae"] = ingr_err(g[seen], g_true[seen], kcal_g[seen])["grams_pmae"]
            rows.append(r)
            if seed == SEEDS[0]:
                for qi in held:
                    m = q == qi
                    if m.sum():
                        per_ingr.append({"fold": k, "ingredient": names[qi], "val_queries": int(m.sum()),
                                         "true_mean_g": float(g_true[m].mean()),
                                         "control": float(np.abs(ctrl[m] - g_true[m]).sum() / g_true[m].sum()),
                                         "name": float(np.abs(g_name[m] - g_true[m]).sum() / g_true[m].sum()),
                                         "generic": float(np.abs(g_gen[m] - g_true[m]).sum() / g_true[m].sum())})
    df = pd.DataFrame(rows)
    df.to_csv(REPORT / "unseen_ingredients.csv", index=False)
    pi = pd.DataFrame(per_ingr).sort_values("val_queries", ascending=False)
    pi.to_csv(REPORT / "unseen_ingredients_per_ingredient.csv", index=False)

    def pct(c: str) -> str:
        m, s = df[c].mean(), df.groupby("fold")[c].mean().std()
        return f"{m:.1%} (± {s:.1%} entre folds)"

    held_names = {k: ", ".join(sorted(names[i] for i in f)) for k, f in enumerate(folds())}
    lines = [
        "# Step 1 (plan v2): weighing ingredients never seen in training, asked for by name (val)", "",
        f"Model B with SigLIP 2 name embeddings as queries, on *pretrained* (not fine-tuned) ConvNeXt-T DINOv3",
        f"tokens, no depth, best Optuna config. {N_FOLDS} folds of {FOLD_SIZE} held-out ingredients (from those",
        f"visible in >= {MIN_TRAIN_DISHES} train dishes), seeds {list(SEEDS)}. Mean over folds and seeds.", "",
        "## Held-out ingredients: grams error per ingredient (sum |error| / sum truth)", "",
        "| Model | grams %MAE | kcal %MAE |", "|---|---|---|",
        f"| control (trained WITH them) | {pct('unseen/control/grams_pmae')} | {pct('unseen/control/kcal_pmae')} |",
        f"| **held out, asked by name** | **{pct('unseen/name/grams_pmae')}** | **{pct('unseen/name/kcal_pmae')}** |",
        f"| held out, asked as generic \"food\" | {pct('unseen/generic/grams_pmae')} | {pct('unseen/generic/kcal_pmae')} |",
        f"| constant (median visible ingredient) | {pct('unseen/constant/grams_pmae')} | {pct('unseen/constant/kcal_pmae')} |",
        "",
        "Same metric on the ingredients that were *not* held out: control "
        f"{df['seen/control/grams_pmae'].mean():.1%}, fold models {df['seen/name/grams_pmae'].mean():.1%}.", "",
        "## Dishes that contain a held-out ingredient: dish totals", "",
        "| Model | mass %MAE | kcal %MAE |", "|---|---|---|",
        f"| control | {pct('dish/control/mass_pmae')} | {pct('dish/control/kcal_pmae')} |",
        f"| held out, by name | {pct('dish/name/mass_pmae')} | {pct('dish/name/kcal_pmae')} |",
        f"| held out, generic | {pct('dish/generic/mass_pmae')} | {pct('dish/generic/kcal_pmae')} |", "",
        "## Per held-out ingredient (seed 0, grams %MAE), most frequent in val first", "",
        pi.head(30).round(3).to_markdown(index=False), "",
        "## Folds", "", *[f"- fold {k}: {v}" for k, v in held_names.items()], "",
    ]
    (REPORT / "unseen_ingredients.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["folds", "runs", "report", "all"])
    stage = ap.parse_args().stage
    if stage == "folds":
        names = vocab().name
        for k, f in enumerate(folds()):
            print(f"fold {k}: " + ", ".join(sorted(names[i] for i in f)))
    if stage in ("runs", "all"):
        stage_runs()
    if stage in ("report", "all"):
        stage_report()


if __name__ == "__main__":
    main()
