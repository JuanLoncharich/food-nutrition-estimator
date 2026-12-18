"""Runs of the end-to-end Model B, in stages (each run is skipped if its result.json exists):

  lr      da2_metric, seed 0: lr {3e-5, 1e-4} x aux {0, 1}
  seeds   best (lr, aux) by val objective (true ingredients, as in the Optuna search): seeds 1, 2
  depth   best (lr, aux) with sensor depth and without depth, seeds 0-2
  report  reports/model_b/e2e.md + e2e_runs.csv, next to the frozen-feature runs

    uv run scripts/sweep_e2e_model_b.py all
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

RUNS = Path("runs/model_b_e2e")
REPORT = Path("reports/model_b")
LRS, AUXS = [3e-5, 1e-4], [0.0, 1.0]


def run(depth: str, lr: float, aux: float, seed: int) -> None:
    name = f"{depth}_lr{lr:g}_aux{aux:g}_s{seed}"
    if (RUNS / name / "result.json").exists():
        print(f"skip {name}", flush=True)
        return
    print(f"=== {name}", flush=True)
    subprocess.run([sys.executable, "scripts/train_e2e_model_b.py", "--depth", depth, "--lr", str(lr),
                    "--aux", str(aux), "--seed", str(seed)], check=True)


def results() -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted(RUNS.glob("*/result.json"))]
    return pd.DataFrame([{k: v for k, v in r.items() if k not in ("args", "config")} for r in rows])


def best_setting() -> tuple[float, float]:
    df = results()
    df = df[(df.depth == "da2_metric") & (df.seed == 0)]
    b = df.sort_values("true_q/objective").iloc[0]
    return float(b.lr), float(b.aux)


def report() -> None:
    df = results()
    REPORT.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORT / "e2e_runs.csv", index=False)
    lr, aux = best_setting()

    def summary(d: pd.DataFrame, prefixes: list[str]) -> pd.DataFrame:
        cols = [f"{p}/{n}_pmae" for p in prefixes for n in ("mass", "kcal")
                if f"{p}/{n}_pmae" in d and d[f"{p}/{n}_pmae"].notna().any()]
        g = d.groupby("depth")[cols]
        m, s, n = g.mean(), g.std(), g.size()
        t = pd.DataFrame(index=m.index)
        for c in cols:
            t[c] = [f"{a:.1%} ± {b:.1%}" if k > 1 else f"{a:.1%}" for a, b, k in zip(m[c], s[c].fillna(0), n)]
        t["seeds"] = n
        return t

    frozen = pd.read_csv(REPORT / "final_runs.csv")
    best = df[(df.lr == lr) & (df.aux == aux)]
    sweep = df[(df.depth == "da2_metric") & (df.seed == 0)].sort_values("true_q/objective")
    sweep_cols = ["lr", "aux", "best_epoch", "val_map_own", "true_q/mass_pmae", "true_q/kcal_pmae",
                  "true_q/objective", "pred_q/mass_pmae", "pred_q/kcal_pmae", "minutes"]
    lines = [
        "# Model B end to end (val)", "",
        "Backbone unfrozen and trained for grams, warm-started from the selected Model A and the frozen-feature",
        "Model B of the same depth source and seed (LP-FT). Same Model B config and loss as the best Optuna",
        "trial; layer-wise LR decay on the backbone; aux = weight of the ingredient BCE kept as a second task.",
        "Selection on val by the objective with true ingredients (as in the Optuna search). Test untouched.", "",
        "## Stage 1: LR and auxiliary loss (da2_metric, seed 0)", "",
        sweep[[c for c in sweep_cols if c in sweep]].assign(lr=sweep.lr.map("{:g}".format)).round(4).to_markdown(index=False), "",
        f"Chosen: lr {lr:g}, aux {aux:g}.", "",
        "## Frozen features (before) vs end to end (after), %MAE ± sd over seeds", "",
        "`true_q` = Model B alone (true ingredient list); `pred_q` = whole system with the frozen Model A's",
        "predicted ingredients; `pred_q_own` = whole system with the end-to-end network's own ingredient head",
        "(thresholds tuned on val). `other` gets the user's answer in every whole-system row.", "",
        "### Before: frozen features (reports/model_b/final.md)", "",
        summary(frozen, ["true_q", "pred_q"]).to_markdown(), "",
        "### After: end to end", "",
        summary(best, ["true_q", "pred_q", "pred_q_own"]).to_markdown(), "",
    ]
    (REPORT / "e2e.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["lr", "seeds", "depth", "report", "all"])
    stage = ap.parse_args().stage
    if stage in ("lr", "all"):
        for lr in LRS:
            for aux in AUXS:
                run("da2_metric", lr, aux, 0)
    if stage in ("seeds", "all"):
        lr, aux = best_setting()
        for seed in (1, 2):
            run("da2_metric", lr, aux, seed)
    if stage in ("depth", "all"):
        lr, aux = best_setting()
        for depth in ("sensor", "none"):
            for seed in (0, 1, 2):
                run(depth, lr, aux, seed)
    if stage in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
