"""Optuna search for Model B. Objective (minimise) = mean of dish-mass %MAE and dish-kcal %MAE
on val, with the true ingredient list as queries (isolates Model B from Model A's errors).

Resumable: the study lives in runs/model_b/optuna.db; re-running continues up to --n-trials.

    uv run scripts/optuna_model_b.py --n-trials 60
-> runs/model_b/optuna.db, runs/model_b/best_params.json
"""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import optuna
import torch

from food_nutrition.model_b.data import build_targets, depth_stats, load_split
from food_nutrition.model_b.train import Config, fit

OUT = Path("runs/model_b")
EPOCHS = 40
DEPTH_OPTIONS = ["da2_rel", "da2_metric"]


def suggest(trial: optuna.Trial) -> Config:
    d_model = trial.suggest_categorical("d_model", [128, 256, 384])
    return Config(
        depth_source=trial.suggest_categorical("depth_source", DEPTH_OPTIONS),
        depth_fusion=trial.suggest_categorical("depth_fusion", ["sum", "concat"]),
        d_model=d_model,
        n_layers=trial.suggest_int("n_layers", 1, 4),
        n_heads=trial.suggest_categorical("n_heads", [4, 8]),
        ff_mult=trial.suggest_categorical("ff_mult", [2, 4]),
        dropout=trial.suggest_float("dropout", 0.0, 0.3),
        lr=trial.suggest_float("lr", 1e-4, 1e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-3, 0.1, log=True),
        w_kcal=trial.suggest_float("w_kcal", 0.2, 0.8),
        w_dish=trial.suggest_float("w_dish", 0.0, 1.0),
        epochs=EPOCHS,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path("data/cache/b_feats_meta.json").read_text())
    grid = tuple(meta["grid_hw"])

    targets = {s: build_targets(s) for s in ("train", "val")}
    data = {}
    for src in DEPTH_OPTIONS:
        norm = depth_stats(src)
        data[src] = (load_split("train", src, True, targets["train"], norm),
                     load_split("val", src, False, targets["val"], norm))

    def objective(trial: optuna.Trial) -> float:
        cfg = dataclasses.replace(suggest(trial), epochs=args.epochs)
        tr, va = data[cfg.depth_source]
        t0 = time.time()

        def report(epoch, value):
            trial.report(value, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        try:
            best, _, _ = fit(cfg, tr, va, grid, report=report)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise optuna.TrialPruned()
        trial.set_user_attr("metrics", best)
        trial.set_user_attr("minutes", (time.time() - t0) / 60)
        print(f"trial {trial.number}: objective {best['objective']:.4f} (mass {best['mass_pmae']:.3f}, "
              f"kcal {best['kcal_pmae']:.3f}, epoch {best['epoch']}) {(time.time() - t0) / 60:.1f} min", flush=True)
        return best["objective"]

    study = optuna.create_study(
        study_name="model_b", storage=f"sqlite:///{out / 'optuna.db'}", load_if_exists=True, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=0, multivariate=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=10))
    done = len([t for t in study.trials if t.state.is_finished()])
    study.optimize(objective, n_trials=max(args.n_trials - done, 0))

    best = study.best_trial
    cfg = dataclasses.asdict(Config(**{**best.params, "epochs": args.epochs}))
    (out / "best_params.json").write_text(json.dumps({"trial": best.number, "objective": best.value,
                                                      "config": cfg, "metrics": best.user_attrs.get("metrics")},
                                                     indent=1))
    print("best:", json.dumps(cfg))


if __name__ == "__main__":
    main()
