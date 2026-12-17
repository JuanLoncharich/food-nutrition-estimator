"""Collect Model A fine-tuning runs into reports/model_a/finetune.md (+ figures).

Reads runs/model_a/*/summary.json and log.csv; compares with the linear probe. Val only.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from food_nutrition import metrics as M
from food_nutrition.model_a.data import load_targets

RUNS = Path("runs/model_a")
OUT = Path("reports/model_a")
COLORS = {"dinov2_vits14": "#2a78d6", "convnext_tiny_in22k": "#eb6834", "convnext_tiny_dinov3": "#1baf7a"}


def load_runs() -> pd.DataFrame:
    rows = []
    for s in sorted(RUNS.glob("*/summary.json")):
        j = json.loads(s.read_text())
        a = j["args"]
        rows.append({"run": s.parent.name, "backbone": a["backbone"], "lr": a["lr"], "seed": a["seed"],
                     "loss": a["loss"], "val_map": j["val_map"], "f1_micro@0.5": j["val_f1_micro@0.5"],
                     "f1_macro@0.5": j["val_f1_macro@0.5"], "f1_micro@best_thr": j["val_f1_micro@best_thr"],
                     "best_epoch": j["best_epoch"], "last_epoch_map": j["final_epoch_val_map"],
                     "minutes": j["minutes"]})
    return pd.DataFrame(rows)


def main() -> None:
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    df = load_runs()
    df.sort_values(["backbone", "loss", "lr", "seed"]).to_csv(OUT / "finetune_runs.csv", index=False)  # runs/ isn't in git
    probe = pd.DataFrame(json.loads((OUT / "linear_probe.json").read_text())["table"]).set_index("backbone")
    va_ids, Yva = load_targets("val")
    plates = pd.read_csv("data/splits/plates.csv").set_index("dish_id").plate_id.loc[va_ids].to_numpy()

    lines = ["# Model A, step 2: fine-tuning", "",
             "Full fine-tuning, same recipe for every backbone (see `scripts/train_model_a.py`). "
             "Model selection = best epoch by val mAP. **Val only; test untouched.**", ""]

    sweep = df[(df.seed == 0) & (df.loss == "bce")].pivot_table(index="backbone", columns="lr", values="val_map")
    lines += ["## LR sweep (seed 0, BCE): val mAP", "", sweep.round(3).to_markdown(), ""]
    best_lr = sweep.idxmax(axis=1)

    final = df[df.apply(lambda r: r.loss == "bce" and r.lr == best_lr.get(r.backbone), axis=1)]
    agg = final.groupby("backbone").agg(
        lr=("lr", "first"), seeds=("seed", "nunique"), map_mean=("val_map", "mean"), map_sd=("val_map", "std"),
        f1_micro=("f1_micro@0.5", "mean"), f1_macro=("f1_macro@0.5", "mean"),
        f1_micro_best_thr=("f1_micro@best_thr", "mean"), best_epoch=("best_epoch", "mean"),
        minutes=("minutes", "mean"))
    agg["probe_map"] = probe.loc[agg.index, "val mAP"].astype(float)
    agg["gain_vs_probe"] = agg.map_mean - agg.probe_map
    agg = agg.sort_values("map_mean", ascending=False)
    lines += ["## Best LR, all seeds (BCE)", "",
              "Mean over seeds (sd = between-seed standard deviation). F1 columns at threshold 0.5 "
              "unless noted; `f1_micro_best_thr` uses one threshold tuned on val (slightly optimistic).", "",
              agg.round(4).to_markdown(), ""]

    # Seed-averaged probabilities per backbone -> plate bootstrap of the paired difference.
    probs = {b: np.mean([np.load(RUNS / r / "val_probs.npy") for r in final[final.backbone == b].run], axis=0)
             for b in agg.index}
    boots = {b: M.bootstrap_by_group(plates, lambda i, P=P: M.map_macro(Yva[i], P[i])) for b, P in probs.items()}
    winner = agg.index[0]
    diffs = []
    for b in agg.index[1:]:
        d = boots[winner] - boots[b]
        est = M.map_macro(Yva, probs[winner]) - M.map_macro(Yva, probs[b])
        diffs.append({"comparison": f"{winner} - {b}", "mAP diff (seed-avg probs)": round(est, 4),
                      "95% CI (plates)": f"[{est - 1.96 * d.std():.3f}, {est + 1.96 * d.std():.3f}]",
                      "seed-to-seed sd of winner": round(float(agg.loc[winner, "map_sd"]), 4)})
    if diffs:
        lines += ["## Is the winner really better?", "",
                  "Two sources of noise: which val plates we happened to get (bootstrap over plates, on "
                  "probabilities averaged over seeds) and training randomness (sd across seeds).", "",
                  pd.DataFrame(diffs).to_markdown(index=False), ""]

    other = df[df.loss != "bce"]
    if len(other):
        lines += ["## Loss ablation", "", other.groupby(["backbone", "loss", "lr"])[
            ["val_map", "f1_micro@0.5", "f1_macro@0.5"]].agg(["mean", "std"]).round(4).to_markdown(), ""]

    # Learning curves of seed 0 at the best LR
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for b in agg.index:
        log = pd.read_csv(RUNS / f"{b}_lr{best_lr[b]:g}_s0_bce" / "log.csv")
        ax.plot(log.epoch, log.val_map, color=COLORS.get(b), lw=2, label=f"{b} (lr {best_lr[b]:g})")
        ax.axhline(agg.loc[b, "probe_map"], color=COLORS.get(b), lw=1, ls=":")
    ax.set(xlabel="epoch", ylabel="val mAP")
    ax.set_title("Val mAP per epoch, seed 0 (dotted = linear probe)", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(color="#e4e3df", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "figures/finetune_curves.png", dpi=130)
    plt.close(fig)
    lines += ["![curves](figures/finetune_curves.png)", "", "## All runs", "",
              df.sort_values(["backbone", "loss", "lr", "seed"]).round(4).to_markdown(index=False), ""]
    (OUT / "finetune.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
