"""Final Model B runs with the best Optuna config, 3 seeds per depth source:

  best DA-V2 source (chosen by Optuna)   the deployable model
  sensor                                 "ceiling": what perfect depth would give
  none                                   how much depth helps at all

Each run is evaluated on val two ways: true ingredient list as queries (Model B alone) and
Model A's predictions as queries (the whole system). Test stays untouched.

    uv run scripts/final_model_b.py
-> runs/model_b/final/<run>/{best.pt, result.json}, reports/model_b/final.md
"""

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from food_nutrition.model_b.data import build_targets, depth_stats, hidden_density, load_split, predicted_queries
from food_nutrition.model_b.train import Config, deploy_density, dish_metrics, fit, make_model, predict


def export_optuna(db: Path, report: Path) -> list[str]:
    """Versionable record of the search: every trial, parameter importances, history plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import optuna

    study = optuna.load_study(study_name="model_b", storage=f"sqlite:///{db}")
    trials = study.trials_dataframe(attrs=("number", "value", "state", "params", "duration", "user_attrs"))
    trials.to_csv(report / "optuna_trials.csv", index=False)
    states = trials.state.value_counts().to_dict()
    try:
        imp = optuna.importance.get_param_importances(study)
        imp_md = pd.Series(imp, name="importance").round(3).to_frame().to_markdown()
    except Exception as e:  # importance needs enough completed trials
        imp_md = f"(not available: {e})"
    done = trials[trials.state == "COMPLETE"].sort_values("number")
    (report / "figures").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.scatter(done.number, done.value, s=14, color="#2a78d6", label="completed trial")
    ax.plot(done.number, done.value.cummin(), color="#52514e", lw=1.5, label="best so far")
    ax.set(xlabel="trial", ylabel="objective (mean %MAE mass, kcal)")
    ax.set_title("Optuna search for Model B (val)", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(color="#e4e3df", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(report / "figures/optuna_history.png", dpi=130)
    plt.close(fig)
    top = done.nsmallest(5, "value")[["number", "value"] + [c for c in done.columns if c.startswith("params_")]]
    return ["## Optuna search", "", f"Trials by state: {states}. All trials: `optuna_trials.csv`.", "",
            "![history](figures/optuna_history.png)", "", "Parameter importance (fANOVA):", "", imp_md, "",
            "Top 5 trials:", "", top.round(4).to_markdown(index=False), ""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs/model_b"))
    ap.add_argument("--report", type=Path, default=Path("reports/model_b"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, help="override (dry runs only)")
    args = ap.parse_args()
    RUNS, REPORT, SEEDS = args.runs, args.report, args.seeds
    best = json.loads((RUNS / "best_params.json").read_text())
    base = Config(**best["config"])
    if args.epochs:
        base = dataclasses.replace(base, epochs=args.epochs)
    meta = json.loads(Path("data/cache/b_feats_meta.json").read_text())
    grid = tuple(meta["grid_hw"])
    thr = np.array(json.loads(Path("data/model_a_thresholds.json").read_text())["thresholds"])
    t_tr, t_va = build_targets("train"), build_targets("val")
    probs_va = np.load("data/cache/a_probs_val.npy")
    q_pred, dens_pred = predicted_queries(probs_va, thr, t_va, t_tr, Q=32)
    dens_true = deploy_density(t_va, hidden_density(t_tr))

    rows = []
    for src in (base.depth_source, "sensor", None):
        norm = depth_stats(src) if src else None
        tr = load_split("train", src, True, t_tr, norm)
        va = load_split("val", src, False, t_va, norm)
        for seed in SEEDS:
            name = f"{src or 'nodepth'}_s{seed}"
            out = RUNS / "final" / name
            res_path = out / "result.json"
            if res_path.exists():
                rows.append(json.loads(res_path.read_text()))
                continue
            cfg = dataclasses.replace(base, depth_source=src, seed=seed)
            b, state, hist = fit(cfg, tr, va, grid)
            model = make_model(cfg, t_tr.hidden_idx + 1, tr.feats.shape[-1], grid).cuda()
            model.load_state_dict(state)
            # predicted-query run: pad the dataset's q to the predicted layout
            g_true = predict(model, va, "cuda")
            g_pred = predict(model, va, "cuda", q_override=q_pred)
            m_true = dish_metrics(g_true, dens_true, t_va.dish_totals)
            m_pred = dish_metrics(g_pred, dens_pred, t_va.dish_totals)
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"model": state, "config": dataclasses.asdict(cfg), "grid_hw": grid}, out / "best.pt")
            pd.DataFrame(hist).to_csv(out / "log.csv", index=False)
            row = {"depth": src or "none", "seed": seed, "best_epoch": b["epoch"],
                   **{f"true_q/{k}": v for k, v in m_true.items()}, **{f"pred_q/{k}": v for k, v in m_pred.items()}}
            res_path.write_text(json.dumps(row, indent=1))
            rows.append(row)
            print(f"{name}: true-q mass {m_true['mass_pmae']:.3f} kcal {m_true['kcal_pmae']:.3f} | "
                  f"pred-q mass {m_pred['mass_pmae']:.3f} kcal {m_pred['kcal_pmae']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    cols = [f"{q}/{n}_{k}" for q in ("true_q", "pred_q") for n in ("mass", "kcal", "fat", "carb", "protein")
            for k in ("mae", "pmae")]
    agg = df.groupby("depth")[cols].agg(["mean", "std"])

    def fmt(q: str, unit: str) -> pd.DataFrame:
        t = pd.DataFrame(index=agg.index)
        for n, u in (("mass", "g"), ("kcal", "kcal"), ("fat", "g"), ("carb", "g"), ("protein", "g")):
            mae, p = agg[(f"{q}/{n}_mae", "mean")], agg[(f"{q}/{n}_pmae", "mean")]
            sd = agg[(f"{q}/{n}_pmae", "std")]
            t[n] = [f"{a:.1f} {u} ({b:.1%} ± {c:.1%})" for a, b, c in zip(mae, p, sd)]
        return t

    REPORT.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORT / "final_runs.csv", index=False)
    optuna_lines = export_optuna(RUNS / "optuna.db", REPORT)
    lines = [
        "# Model B: final runs (val)", "",
        f"Best Optuna trial #{best['trial']} (objective {best['objective']:.4f} = mean of mass and kcal %MAE).",
        "Config: `" + json.dumps(best["config"]) + "`", "",
        "Each cell: dish-level MAE (%MAE = MAE / mean truth, as in the Nutrition5k paper, ± sd over 3 seeds).", "",
        "## Model B alone (true ingredient list as queries)", "", fmt("true_q", "").to_markdown(), "",
        "## Whole system (Model A's predicted ingredients as queries)", "",
        "`other` gets the user's answer (true density); HIDDEN the train-average density.", "",
        fmt("pred_q", "").to_markdown(), "",
        f"Model A used: `{meta['model_a']['backbone']}` ({meta['model_a']['loss']}, lr {meta['model_a']['lr']}), "
        f"mean val mAP {meta['model_a']['mean_val_map']:.3f}.", "",
        *optuna_lines,
    ]
    (REPORT / "final.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
