"""Linear probe: frozen backbone features -> one logistic regression per class.

Same recipe for every backbone, so differences come from the features alone:
standardise features (train stats), Linear(d, n_classes) with BCE, bias initialised to each
class's prior, full-batch Adam, L2 strength picked by val mAP. Reports on val only.

    uv run scripts/linear_probe.py   # after scripts/extract_features.py
-> reports/model_a/linear_probe.md, .json, figures/
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from food_nutrition import metrics as M
from food_nutrition.model_a import backbones
from food_nutrition.model_a.data import load_classes, load_targets

FEATS = Path("data/features")
OUT = Path("reports/model_a")
L2_GRID = [0.0, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
STEPS, LR, SEED = 600, 1e-2, 0
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # dataviz reference palette, slots 1-3


def load(name: str, split: str, ids_expected: list[str]) -> torch.Tensor:
    d = torch.load(FEATS / name / f"{split}.pt")
    assert d["dish_ids"] == ids_expected, f"{name}/{split}: dish order differs from targets"
    return d["features"]


def fit(Xtr: torch.Tensor, Ytr: torch.Tensor, l2: float) -> torch.nn.Linear:
    torch.manual_seed(SEED)
    lin = torch.nn.Linear(Xtr.shape[1], Ytr.shape[1]).cuda()
    prior = Ytr.mean(0).clamp(1e-4, 1 - 1e-4)
    with torch.no_grad():
        lin.bias.copy_(torch.log(prior / (1 - prior)))  # start from "predict the class frequency"
    opt = torch.optim.Adam(lin.parameters(), lr=LR)
    for _ in range(STEPS):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(lin(Xtr), Ytr) + l2 * lin.weight.square().sum()
        loss.backward()
        opt.step()
    return lin


def probe(name: str, tr_ids, Ytr, va_ids, Yva) -> dict:
    Xtr, Xva = load(name, "train", tr_ids), load(name, "val", va_ids)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva = ((Xtr - mu) / sd).cuda(), ((Xva - mu) / sd).cuda()
    Ytr_t = torch.from_numpy(Ytr).cuda()
    sweep = {}
    for l2 in L2_GRID:
        lin = fit(Xtr, Ytr_t, l2)
        with torch.no_grad():
            P = torch.sigmoid(lin(Xva)).cpu().numpy()
            Ptr = torch.sigmoid(lin(Xtr)).cpu().numpy()
        sweep[l2] = {"val_map": M.map_macro(Yva, P), "train_map": M.map_macro(Ytr, Ptr), "P": P}
    best = max(sweep, key=lambda k: sweep[k]["val_map"])
    return {"best_l2": best, "P": sweep[best]["P"], "train_map": sweep[best]["train_map"],
            "sweep": {k: round(v["val_map"], 4) for k, v in sweep.items()}}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    classes = load_classes()
    tr_ids, Ytr = load_targets("train")
    va_ids, Yva = load_targets("val")
    plates = pd.read_csv("data/splits/plates.csv").set_index("dish_id").plate_id
    groups = plates.loc[va_ids].to_numpy()

    res = {name: probe(name, tr_ids, Ytr, va_ids, Yva) for name in backbones.BACKBONES}

    # Resampling plates duplicates positives, which inflates AP (bootstrap mean > estimate), so
    # percentile CIs come out shifted. Use estimate +- 1.96 * bootstrap SE instead.
    rows, boot, point = [], {}, {}
    for name, r in res.items():
        P = r["P"]
        boot[name] = M.bootstrap_by_group(groups, lambda i: M.map_macro(Yva[i], P[i]))
        point[name] = M.map_macro(Yva, P)
        se = boot[name].std()
        thr, f1_best = M.best_global_threshold(Yva, P)
        f05 = M.f1_scores(Yva, P, 0.5)
        rows.append({
            "backbone": name, "timm id": backbones.BACKBONES[name],
            "val mAP": round(point[name], 3),
            "95% CI": f"[{point[name] - 1.96 * se:.3f}, {point[name] + 1.96 * se:.3f}]",
            "train mAP": round(r["train_map"], 3),
            "F1 micro @0.5": round(f05["f1_micro"], 3), "F1 macro @0.5": round(f05["f1_macro"], 3),
            "F1 micro @best thr": f"{f1_best:.3f} (thr {thr:.2f})", "best L2": r["best_l2"],
        })
    table = pd.DataFrame(rows).sort_values("val mAP", ascending=False)
    winner = table.backbone.iloc[0]

    # paired differences: same bootstrap seed -> same plate resamples for every backbone
    diffs = []
    for name in table.backbone.iloc[1:]:
        d, est = boot[winner] - boot[name], point[winner] - point[name]
        diffs.append({"comparison": f"{winner} - {name}", "mAP diff": round(est, 3),
                      "95% CI": f"[{est - 1.96 * d.std():.3f}, {est + 1.96 * d.std():.3f}]",
                      "share of resamples with diff <= 0": round(float((d <= 0).mean()), 3)})

    # per-class AP vs train frequency
    n_train = classes.n_train.to_numpy()
    ap = {name: M.ap_per_class(Yva, r["P"]) for name, r in res.items()}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for color, name in zip(SERIES, table.backbone):
        ax.scatter(n_train, ap[name], s=14, color=color, alpha=0.75, linewidths=0, label=name)
    ax.set_xscale("log")
    ax.set_xticks([20, 50, 100, 200, 500], labels=["20", "50", "100", "200", "500"])
    ax.minorticks_off()
    ax.set(xlabel="train dishes with the class (log)", ylabel="val AP", ylim=(0, 1.02))
    ax.set_title("Per-class val AP vs. train examples (linear probe)", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(color="#e4e3df", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "figures/probe_ap_vs_freq.png", dpi=130)
    plt.close(fig)

    per_class = classes[["class_idx", "name", "n_train", "n_val"]].assign(
        **{f"AP {n}": np.round(a, 3) for n, a in ap.items()})
    win_ap = per_class[f"AP {winner}"]
    bins = pd.cut(per_class.n_train, [0, 50, 100, 300, 10_000], labels=["20-49", "50-99", "100-299", "300+"])
    by_freq = per_class[per_class.n_val > 0].groupby(bins, observed=True)[[f"AP {n}" for n in table.backbone]].mean()

    lines = [
        "# Model A, step 1: linear probe of frozen backbones", "",
        "Frozen features (448x336 input) -> one logistic regression per class (95 + `other`). "
        "Same recipe for all backbones; L2 picked by val mAP. **Val only; test untouched.**", "",
        "- mAP macro averages AP over classes with >= 1 positive in val "
        f"({int((Yva.sum(0) > 0).sum())} of {Yva.shape[1]}).",
        "- 95% CIs: estimate ± 1.96 SE, SE from a bootstrap over val *plates* (1000 resamples), "
        "not dishes. Percentile CIs are biased here: duplicated plates inflate AP.",
        "- `F1 @best thr` uses one threshold for all classes tuned on val itself, so it is slightly optimistic.", "",
        table.to_markdown(index=False), "",
        "## Is the winner really better?", "",
        "Paired bootstrap (same plate resamples for every backbone):", "",
        pd.DataFrame(diffs).to_markdown(index=False), "",
        "## Where it fails: AP by class frequency", "",
        "Mean val AP of classes grouped by number of train dishes:", "",
        by_freq.round(3).to_markdown(), "",
        "![per-class AP](figures/probe_ap_vs_freq.png)", "",
        f"Hardest classes for `{winner}` (with >= 3 val positives):", "",
        per_class[per_class.n_val >= 3].nsmallest(10, f"AP {winner}").to_markdown(index=False), "",
        f"`other` AP: " + ", ".join(f"{n} {ap[n][-1]:.3f}" for n in table.backbone), "",
        "L2 sweep (val mAP): " + "; ".join(f"{n}: {res[n]['sweep']}" for n in table.backbone), "",
    ]
    (OUT / "linear_probe.md").write_text("\n".join(lines) + "\n")
    json.dump({"table": rows, "diffs": diffs, "sweeps": {n: {str(k): v for k, v in r["sweep"].items()}
                                                         for n, r in res.items()}},
              open(OUT / "linear_probe.json", "w"), indent=1)
    print("\n".join(lines))
    _ = win_ap


if __name__ == "__main__":
    main()
