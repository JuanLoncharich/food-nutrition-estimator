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

Few-shot follow-up: how many weighed examples of a new food are needed? Each held-out ingredient
gets back its label in n train dishes (n in SHOTS, nested: the 1 is among the 5, etc.), the rest of
its dishes stay unlabelled, and the same evaluation is repeated.

    uv run scripts/unseen_ingredients.py fewshot
-> runs/unseen/fold<k>_shot<n>_s<seed>/, reports/unseen_fewshot.md, reports/figures/unseen_fewshot.png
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
SHOTS = (1, 5, 10, 20)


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


def shot_pairs(held: frozenset[int], n: int) -> frozenset[tuple[str, int]]:
    """(dish, ingredient) pairs whose label is given back: n train dishes per held-out ingredient,
    drawn in a fixed order per ingredient so that smaller n are subsets of larger ones."""
    t = build_text_targets("train")
    pairs = set()
    for q in held:
        dishes = np.flatnonzero((t.q_idx == q).any(1))
        order = np.random.default_rng(1000 + q).permutation(dishes)
        pairs |= {(t.dish_ids[i], q) for i in order[:n]}
    return frozenset(pairs)


def stage_fewshot() -> None:
    best = json.loads(Path("runs/model_b/best_params.json").read_text())
    base = dataclasses.replace(Config(**best["config"]), depth_source=None)
    grid = tuple(json.loads(Path("data/cache/b_feats_meta_pt.json").read_text())["grid_hw"])
    T = torch.from_numpy(text_embeddings())
    va_full = load_split("val", None, False, build_text_targets("val"), None, FEATS)
    for k, held in enumerate(folds()):
        va_sel = load_split("val", None, False, selection_targets(held), None, FEATS)
        for n in SHOTS:
            keep = shot_pairs(held, n)
            tr = load_split("train", None, True, build_text_targets("train", held, keep), None, FEATS)
            for seed in SEEDS:
                out = RUNS / f"fold{k}_shot{n}_s{seed}"
                if (out / "result.json").exists():
                    continue
                cfg = dataclasses.replace(base, seed=seed)
                b, state, hist = fit(cfg, tr, va_sel, grid, query_text=T)
                model = make_model(cfg, 0, tr.feats.shape[-1], grid, T).cuda()
                model.load_state_dict(state)
                out.mkdir(parents=True, exist_ok=True)
                np.save(out / "val_grams.npy", predict(model, va_full, "cuda"))
                pd.DataFrame(hist).to_csv(out / "log.csv", index=False)
                (out / "result.json").write_text(json.dumps({"fold": k, "shots": n, "seed": seed,
                                                             "labelled_pairs": len(keep), "best_epoch": b["epoch"]}))
                print(f"fold{k}_shot{n}_s{seed}: {len(keep)} labelled pairs, best epoch {b['epoch']}", flush=True)


def stage_fewshot_report() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_va, t_tr = build_text_targets("val"), build_text_targets("train")
    dens = deploy_density(t_va, hidden_density(t_tr))
    q, g_true, kcal_g = t_va.q_idx, t_va.grams, t_va.density[..., 0]
    rows, close = [], []
    for k, held in enumerate(folds()):
        h = np.isin(q, list(held))
        dishes = h.any(1)
        for seed in SEEDS:
            ctrl = np.load(RUNS / f"control_s{seed}" / "val_grams.npy")
            runs = [(0, RUNS / f"fold{k}_s{seed}")] + [(n, RUNS / f"fold{k}_shot{n}_s{seed}") for n in SHOTS]
            for n, run in runs + [("all", RUNS / f"control_s{seed}")]:
                g = np.load(run / "val_grams.npy")
                e = ingr_err(g[h], g_true[h], kcal_g[h])
                d = dish_metrics(g[dishes], dens[dishes], t_va.dish_totals[dishes])
                rows.append({"fold": k, "seed": seed, "shots": str(n), "grams_pmae": e["grams_pmae"],
                             "kcal_pmae": e["kcal_pmae"], "dish_mass_pmae": d["mass_pmae"],
                             "dish_kcal_pmae": d["kcal_pmae"]})
                if n != "all":
                    for qi in held:
                        m = q == qi
                        if m.sum():
                            err = lambda x: np.abs(x[m] - g_true[m]).sum() / g_true[m].sum()
                            close.append({"shots": str(n), "seed": seed, "ingredient": int(qi),
                                          "within_10pts": bool(err(g) - err(ctrl) < 0.10)})
    df = pd.DataFrame(rows)
    df.to_csv(REPORT / "unseen_fewshot.csv", index=False)
    order = ["0", *[str(n) for n in SHOTS], "all"]
    agg = df.groupby("shots")[["grams_pmae", "kcal_pmae", "dish_mass_pmae", "dish_kcal_pmae"]].mean().loc[order]
    sd = df.groupby(["shots", "fold"])["grams_pmae"].mean().groupby("shots").std().loc[order]
    cl = pd.DataFrame(close).groupby("shots").within_10pts.mean().reindex(order)
    n_train = {str(n): n for n in SHOTS} | {"0": 0}
    table = pd.DataFrame({
        "labelled train dishes per new food": [("all (control)" if s == "all" else s) for s in order],
        "grams %MAE (new foods)": [f"{a:.1%} ± {b:.1%}" for a, b in zip(agg.grams_pmae, sd.fillna(0))],
        "kcal %MAE (new foods)": [f"{a:.1%}" for a in agg.kcal_pmae],
        "dishes with a new food: mass / kcal %MAE": [f"{a:.1%} / {b:.1%}" for a, b in
                                                     zip(agg.dish_mass_pmae, agg.dish_kcal_pmae)],
        "new foods within 10 pts of control": [("-" if s == "all" else f"{c:.0%}") for s, c in zip(order, cl)],
    })
    ctrl_n = int(np.median([(t_tr.q_idx == qi).any(1).sum() for f in folds() for qi in f]))

    (REPORT / "figures").mkdir(parents=True, exist_ok=True)
    xs = [n_train[s] for s in order[:-1]]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(xs, agg.grams_pmae[:-1] * 100, color="#2a78d6", lw=2, marker="o", ms=8, label="held-out foods, asked by name")
    ax.axhline(agg.grams_pmae["all"] * 100, color="#52514e", lw=1.2, ls="--")
    ax.text(xs[-1], agg.grams_pmae["all"] * 100 + 1.5, f"control: all examples (median {ctrl_n} dishes)",
            ha="right", color="#52514e", fontsize=9)
    for x, y in zip(xs, agg.grams_pmae[:-1] * 100):
        ax.annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    ax.set(xlabel="weighed train dishes per new food", ylabel="grams error per ingredient (%MAE)",
           xticks=xs, ylim=(0, max(agg.grams_pmae) * 100 + 12))
    ax.set_title("How many examples does a new food need? (val, 3 folds x 2 seeds)", loc="left", fontweight="bold",
                 fontsize=11)
    ax.grid(axis="y", color="#e4e3df", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORT / "figures/unseen_fewshot.png", dpi=130)
    plt.close(fig)

    lines = [
        "# How many weighed examples does a new food need? (plan v2, step 1b, val)", "",
        f"Same setup as `unseen_ingredients.md`. Each held-out ingredient gets its label back in n train dishes",
        f"(nested sets, fixed order per ingredient); in its other train dishes it stays unlabelled. n = 0 is the",
        f"held-out run, \"all\" the control (median {ctrl_n} train dishes per ingredient). Mean of 3 folds x 2 seeds.",
        "Ingredients with fewer train dishes than n get all of them.", "",
        table.to_markdown(index=False), "",
        "![curve](figures/unseen_fewshot.png)", "",
    ]
    (REPORT / "unseen_fewshot.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["folds", "runs", "report", "all", "fewshot", "fewshot_report"])
    stage = ap.parse_args().stage
    if stage == "folds":
        names = vocab().name
        for k, f in enumerate(folds()):
            print(f"fold {k}: " + ", ".join(sorted(names[i] for i in f)))
    if stage in ("runs", "all"):
        stage_runs()
    if stage in ("report", "all"):
        stage_report()
    if stage == "fewshot":
        stage_fewshot()
    if stage in ("fewshot", "fewshot_report"):
        stage_fewshot_report()


if __name__ == "__main__":
    main()
