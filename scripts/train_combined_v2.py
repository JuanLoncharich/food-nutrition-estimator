"""Combined Model B v2: name variants + absent-food queries (bitácora §3.10).

Same data and split as train_combined.py (Nutrition5k + Smart24Food Atlas, 15% of atlas foods held out).
Both variants below use the same text table (canonical names + variants) and architecture:

  base   as in train_combined.py: canonical names only, no absent foods       (seeds 0, 1)
  v2     each query asked by a random variant of its name, plus 2 absent foods
         per sample with target 0 g                                            (seeds 0, 1)
  final  v2 on everything (all atlas photos), epoch picked on Nutrition5k val  (seed 0)
  neg    absent foods only (0-2 per sample, at random), no name variants        (seeds 0, 1)
  final_neg  neg on everything                                                (seed 0)
  neglog / negmix  neg with the per-ingredient loss in log grams (all / half of it),
         against the pull towards the mean (small portions over-, large ones under-predicted)  (seeds 0, 1)

Evaluation (val, held-out atlas foods never trained on):
  full names    canonical name (as before)
  short names   the shortest variant of the atlas name (e.g. "Milanesa a caballo")
  absent foods  2 extra queries for foods not in the photo (fixed per item): grams predicted for them,
                and how much the answers for the present foods move when they are added

    uv run scripts/train_combined_v2.py all
-> runs/combined_v2/<run>/{best.pt, log.csv, result.json, preds.npz}, reports/model_b/combined_v2.md
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from food_nutrition.model_b import combined as C
from food_nutrition.model_b.data import hidden_density, load_split
from food_nutrition.model_b.train import deploy_density, dish_metrics, fit, make_model, predict

sys.path.insert(0, str(Path(__file__).parent))
from train_combined import atlas_metrics, config, width  # noqa: E402

RUNS, REPORT = Path("runs/combined_v2"), Path("reports/model_b")
FEATS, N_NEG = "_pt", 2
W_LOG = {"neglog": 1.0, "negmix": 0.5, "final_neglog": 1.0, "final_negmix": 0.5}
SIZES = [0, 30, 100, 250, np.inf]


def parts(Q: int):
    ds = lambda split, t, train: load_split(split, None, train, t, None, FEATS)
    return (ds("train", C.n5k_targets("train", Q), True), ds("val", C.n5k_targets("val", Q), False),
            ds("train_atlas", C.atlas_targets("train_atlas", Q), True), ds("val_atlas", C.atlas_targets("val_atlas", Q), False))


def eval_queries(ds: C.AugmentedQueries, short: dict[int, int] | None = None, neg: bool = False) -> np.ndarray:
    """Query arrays for evaluation: HIDDEN moved, optionally short names, optionally 2 fixed absent foods."""
    q = ds.t.q_idx.copy()
    if short:
        for k, v in short.items():
            q[q == k] = v
    if neg:
        for i in range(len(q)):
            present = q[i][(q[i] >= 0) & (q[i] != ds.old_hidden) & (q[i] < len(C.text_table()))]
            free = np.flatnonzero(q[i] < 0)[:N_NEG]
            negs = ds.negatives(present, np.random.default_rng((7, i)), len(free))
            q[i, free[: len(negs)]] = negs
    q[q == ds.old_hidden] = ds.new_hidden
    return q


def shortest_variant(variants: dict[int, list[int]], names: list[str]) -> dict[int, int]:
    out = {}
    for k, rows in variants.items():
        cands = [r for r in rows[1:] if names[r] in C.short_forms(names[k])]
        if cands:
            out[k] = min(cands, key=lambda r: len(names[r]))
    return out


def run(name: str, seed: int, final: bool = False) -> None:
    out = RUNS / f"{name}_s{seed}"
    if (out / "result.json").exists():
        return
    Q = width() + N_NEG
    T, variants = C.full_text_table()
    H = len(T)
    n5k_tr, n5k_va, at_tr, at_va = parts(Q)
    train_parts = [n5k_tr, at_tr, at_va] if final else [n5k_tr, at_tr]
    use_var, use_neg = name in ("v2", "final"), name not in ("base",)
    tr = C.AugmentedQueries(C.ConcatPortionDataset(train_parts), H, variants if use_var else None,
                            N_NEG if use_neg else 0, T, random_count=not use_var)
    sel = C.AugmentedQueries(C.ConcatPortionDataset([n5k_va] if final else [n5k_va, at_va]), H)
    cfg = dataclasses.replace(config(seed), w_log=W_LOG.get(name, 0.0))
    Tt = torch.from_numpy(T)
    b, state, hist = fit(cfg, tr, sel, (10, 14), query_text=Tt)
    model = make_model(cfg, 0, 768, (10, 14), Tt).cuda()
    model.load_state_dict(state)
    out.mkdir(parents=True, exist_ok=True)
    names = list(C.names_frame().name) + C.name_variants()[0]
    short = shortest_variant(variants, names)
    preds = {}
    for key, ds in (("n5k", C.AugmentedQueries(n5k_va, H, n_neg=N_NEG, table=T)),
                    ("atlas", C.AugmentedQueries(at_va, H, n_neg=N_NEG, table=T))):
        preds[f"{key}_full"] = predict(model, ds, "cuda", q_override=eval_queries(ds))
        preds[f"{key}_neg"] = predict(model, ds, "cuda", q_override=(qn := eval_queries(ds, neg=True)))
        preds[f"{key}_negq"] = qn
        if key == "atlas":
            preds["atlas_short"] = predict(model, ds, "cuda", q_override=eval_queries(ds, short=short))
    np.savez(out / "preds.npz", **preds)
    torch.save({"model": state, "config": dataclasses.asdict(cfg), "grid_hw": (10, 14),
                "text_table": "data/cache/text_siglip2_n5k_atlas_variants.npy", "hidden": H}, out / "best.pt")
    pd.DataFrame(hist).to_csv(out / "log.csv", index=False)
    (out / "result.json").write_text(json.dumps({"run": name, "seed": seed, "best_epoch": b["epoch"], "train_size": len(tr)}))
    print(f"{name}_s{seed}: best epoch {b['epoch']}, {len(tr)} samples", flush=True)


def by_size(pred: np.ndarray, true: np.ndarray) -> dict:
    """Per portion-size bucket: median bias (pred/true - 1) and %MAE, grouped by true size; and
    calibration (sum pred / sum true - 1) grouped by *predicted* size. Grouped by true size any noisy
    estimator looks pulled towards the mean; grouped by its own answer, a calibrated one is near 0."""
    out = {}
    for lo, hi in zip(SIZES[:-1], SIZES[1:]):
        m = (true > lo) & (true <= hi)
        mp = (pred > lo) & (pred <= hi)
        tag = f">{lo:g} g" if hi == np.inf else f"{lo:g}-{hi:g} g"
        out[f"bias {tag}"] = float(np.median(pred[m] / true[m] - 1))
        out[f"%MAE {tag}"] = float(np.abs(pred[m] - true[m]).sum() / true[m].sum())
        out[f"calib. pred {tag}"] = float(pred[mp].sum() / true[mp].sum() - 1) if mp.any() else np.nan
    return out


def stage_report() -> None:
    Q = width() + N_NEG
    t_tr, t_va = C.n5k_targets("train", Q), C.n5k_targets("val", Q)
    dens = deploy_density(t_va, hidden_density(t_tr))
    t_at = C.atlas_targets("val_atlas", Q)
    T, _ = C.full_text_table()
    rows = []
    for d in sorted(RUNS.glob("*/result.json")):
        r = json.loads(d.read_text())
        p = np.load(d.parent / "preds.npz")
        row = {"run": r["run"], "seed": r["seed"], "best_epoch": r["best_epoch"]}
        m = dish_metrics(p["n5k_full"], dens, t_va.dish_totals)
        row |= {"n5k mass": m["mass_pmae"], "n5k kcal": m["kcal_pmae"]}
        for key, t in (("n5k", t_va), ("atlas", t_at)):
            neg = (p[f"{key}_negq"] != t.q_idx) & (p[f"{key}_negq"] >= 0) & (p[f"{key}_negq"] < len(T))
            row[f"{key} absent: mean g"] = float(p[f"{key}_neg"][neg].mean())
            row[f"{key} absent: share < 5 g"] = float((p[f"{key}_neg"][neg] < 5).mean())
            present = (t.q_idx >= 0) & ~neg
            row[f"{key} present moved by absent (%)"] = float(
                np.abs(p[f"{key}_neg"][present] - p[f"{key}_full"][present]).sum() / p[f"{key}_full"][present].sum())
        if not r["run"].startswith("final"):
            row |= {f"atlas full {k}": v for k, v in atlas_metrics(p["atlas_full"], t_at).items()
                    if k in ("grams_pmae", "within_25pct", "series_spearman")}
            row |= {f"atlas short {k}": v for k, v in atlas_metrics(p["atlas_short"], t_at).items()
                    if k in ("grams_pmae", "within_25pct")}
            row |= {f"atlas {k}": v for k, v in by_size(p["atlas_full"][:, 0], t_at.grams[:, 0]).items()}
            ing = (t_va.q_idx >= 0) & (t_va.q_idx != C.hidden_idx()) & (t_va.grams > 0)
            row |= {f"n5k ingr. {k}": v for k, v in by_size(p["n5k_full"][ing], t_va.grams[ing]).items()}
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(REPORT / "combined_v2_runs.csv", index=False)
    agg = df.groupby("run").mean(numeric_only=True).drop(columns=["seed"]).T
    lines = [
        "# Combined Model B v2: name variants + absent-food queries (val)", "",
        "`base`: canonical names only. `v2`: random name variant per query + 2 absent foods (0 g) per sample.",
        "`final`: v2 on all atlas photos (its atlas numbers include trained photos: only n5k and absent rows count).",
        "Atlas = held-out foods never trained on (except `final`). Mean of seeds 0 and 1.", "",
        "- `atlas full` / `atlas short`: grams %MAE with the full atlas name vs its shortest variant.",
        "- `absent: mean g`: grams predicted for 2 foods that are not in the photo (should be ~0).",
        "- `present moved by absent`: how much the answers for present foods change when absent queries are added.",
        "- `neglog` / `negmix`: `neg` with all / half of the per-ingredient loss in log grams (offset 10 g).",
        "- `bias <size>`: median of pred/true - 1 for portions of that true size (atlas photos, Nutrition5k ingredients).",
        "- `calib. pred <size>`: sum pred / sum true - 1 for portions the model *predicted* in that size (0 = calibrated).", "",
        agg.round(3).to_markdown(), "",
    ]
    (REPORT / "combined_v2.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["runs", "report", "all"])
    stage = ap.parse_args().stage
    if stage in ("runs", "all"):
        for seed in (0, 1):
            run("base", seed)
            run("v2", seed)
        run("final", 0, final=True)
        for seed in (0, 1):
            run("neg", seed)
        run("final_neg", 0, final=True)
        for seed in (0, 1):
            run("neglog", seed)
            run("negmix", seed)
    if stage in ("report", "all"):
        stage_report()


if __name__ == "__main__":
    main()
