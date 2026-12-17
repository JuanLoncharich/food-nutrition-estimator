"""Exploratory analysis -> reports/eda.md + reports/figures/*.png

Population: dishes with metadata AND usable overhead RGB-D (the data our models see),
split into train/val/test by data/splits. Run after build_tables, check_integrity, make_splits.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from PIL import Image

RAW = Path("data/raw/nutrition5k")
PROC = Path("data/processed")
SPLITS = Path("data/splits")
REPORTS = Path("reports")
FIG = REPORTS / "figures"

# Reference palette (dataviz skill): one hue for single-series charts, ink for text.
BLUE, INK, INK2, GRID, SURFACE = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "font.size": 9, "figure.dpi": 130,
})


def save(fig, name: str) -> str:
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)
    return f"figures/{name}"


def load():
    dishes = pd.read_parquet(PROC / "dishes.parquet")
    ingrs = pd.read_parquet(PROC / "dish_ingredients.parquet")
    split = {d: s for s in ("train", "val", "test") for d in (SPLITS / f"{s}_ids.txt").read_text().split()}
    idx = pd.read_parquet(PROC / "overhead_index.parquet")
    ok = set(idx[idx.has_rgb & idx.has_depth_raw & idx.error.isna() & (idx.depth_zero_frac < 0.99)].dish_id)
    dishes = dishes[dishes.dish_id.isin(ok) & dishes.dish_id.isin(split)].assign(split=lambda t: t.dish_id.map(split))
    ingrs = ingrs[ingrs.dish_id.isin(dishes.dish_id)].merge(dishes[["dish_id", "split"]], on="dish_id")
    plates = pd.read_csv(SPLITS / "plates.csv").set_index("dish_id").plate_id
    return dishes, ingrs, plates


def dish_distributions(dishes: pd.DataFrame) -> list[str]:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, col, label in [(axes[0], "total_kcal", "kcal per dish"), (axes[1], "total_mass_g", "grams per dish")]:
        hi = dishes[col].quantile(0.995)  # one 3 kg label error would squash the axis
        ax.hist(dishes[col].clip(upper=hi), bins=60, range=(0, hi), color=BLUE, edgecolor=SURFACE, linewidth=0.5)
        med = dishes[col].median()
        ax.axvline(med, color=INK2, lw=1, ls="--")
        ax.text(med, ax.get_ylim()[1] * 0.95, f" median {med:.0f}", color=INK2, va="top")
        ax.set(title=label, xlabel=f"{label.split()[0]} ({(dishes[col] > hi).sum()} dishes > {hi:.0f} piled in last bin)",
               ylabel="dishes")
    counts = dishes.num_ingrs.value_counts().sort_index()
    axes[2].bar(counts.index, counts.values, color=BLUE, width=0.8)
    axes[2].set(title="ingredients per dish", xlabel="ingredients", ylabel="dishes")
    path = save(fig, "dish_distributions.png")

    desc = dishes[["total_kcal", "total_mass_g", "num_ingrs", "total_fat_g", "total_carb_g", "total_protein_g"]]
    tail = dishes.nlargest(3, "total_kcal")[["dish_id", "total_kcal", "total_mass_g", "num_ingrs"]]
    return [
        "## 1. Dishes: calories, mass, number of ingredients", "",
        f"![dish distributions]({path})", "",
        desc.describe(percentiles=[0.05, 0.5, 0.95]).round(1).to_markdown(), "",
        f"- dishes with exactly 1 ingredient: {(dishes.num_ingrs == 1).sum()} "
        f"({(dishes.num_ingrs == 1).mean():.0%}), mostly the first step of an incremental scan",
        f"- highest-kcal dishes: {tail.values.tolist()}", "",
    ]


def ingredient_frequency(ingrs: pd.DataFrame, table: pd.DataFrame) -> list[str]:
    n_all = ingrs.groupby("ingr_id").dish_id.nunique()
    n_train = ingrs[ingrs.split == "train"].groupby("ingr_id").dish_id.nunique()
    test_ids = set(ingrs[ingrs.split == "test"].ingr_id)
    unseen_in_train = test_ids - set(n_train.index)
    test_rows = ingrs[ingrs.split == "test"]
    unseen_mass = test_rows[test_rows.ingr_id.isin(unseen_in_train)].grams.sum() / test_rows.grams.sum()

    rows = []
    for name, n in [("all usable dishes", n_all), ("train split only", n_train)]:
        rows.append({"counted over": name, "ingredients present": len(n),
                     **{f"< {t} dishes": int((n < t).sum()) for t in (5, 10, 50)},
                     ">= 50 dishes": int((n >= 50).sum())})

    fig, ax = plt.subplots(figsize=(8, 3.4))
    s = n_train.sort_values(ascending=False).values
    ax.plot(np.arange(1, len(s) + 1), s, color=BLUE, lw=2)
    ax.set_yscale("log")
    for t in (5, 10, 50):
        k = int((s >= t).sum())
        ax.axhline(t, color=INK2, lw=0.8, ls="--")
        ax.text(2, t, f"{k} ingredients in >= {t} dishes", color=INK2, ha="left", va="bottom")
    ax.set(title="Ingredient frequency in train (rank vs. dishes containing it)",
           xlabel="ingredient rank", ylabel="dishes (log)")
    path = save(fig, "ingredient_frequency.png")

    top = n_train.sort_values(ascending=False).head(25)
    names = table.set_index("ingr_id").ingr_name
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh([names.get(i, i) for i in top.index][::-1], top.values[::-1], color=BLUE, height=0.7)
    ax.set(title="25 most common ingredients (train dishes)", xlabel="dishes")
    ax.grid(axis="y", visible=False)
    path_top = save(fig, "top_ingredients.png")

    mass_share = ingrs.groupby("ingr_id").grams.sum().sort_values(ascending=False)
    cover = (mass_share.cumsum() / mass_share.sum())
    return [
        "## 2. Ingredient frequency (matters for Model A)", "",
        "Counts are *dishes containing the ingredient* (not grams).", "",
        pd.DataFrame(rows).to_markdown(index=False), "",
        f"![ingredient frequency]({path})", "",
        f"![top ingredients]({path_top})", "",
        f"- ingredients in test that never appear in train: {len(unseen_in_train)} "
        f"({unseen_mass:.1%} of test grams): Model A cannot learn these from Nutrition5k train.",
        f"- the {int((cover < 0.9).sum()) + 1} heaviest ingredients cover 90% of all grams; "
        f"{int((cover < 0.99).sum()) + 1} cover 99%.", "",
    ]


def macro_regression(dishes: pd.DataFrame, plates: pd.Series) -> tuple[list[str], dict]:
    d = dishes[dishes.total_kcal > 0]
    X = d[["total_protein_g", "total_carb_g", "total_fat_g"]].rename(columns=lambda c: c.split("_")[1])
    y = d.total_kcal
    ols = sm.OLS(y, X).fit()  # no constant -> no intercept
    # Scans of the same plate are near-copies, so rows are not independent. Clustering the
    # standard errors by plate gives honest(er) CIs for the same coefficients.
    clu = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": d.dish_id.map(plates).factorize()[0]})
    expected = {"protein": 4.0, "carb": 4.0, "fat": 9.0}
    ci, ci_c = ols.conf_int(), clu.conf_int()
    tab = pd.DataFrame({
        "coef (kcal/g)": ols.params, "95% CI (OLS)": [f"[{a:.3f}, {b:.3f}]" for a, b in ci.values],
        "95% CI (clustered by plate)": [f"[{a:.3f}, {b:.3f}]" for a, b in ci_c.values],
        "Atwater": pd.Series(expected), "coef - Atwater": ols.params - pd.Series(expected),
    }).round(3)

    resid = y - ols.fittedvalues
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].scatter(y, ols.fittedvalues, s=8, color=BLUE, alpha=0.5, linewidths=0)
    lim = [0, float(max(y.max(), ols.fittedvalues.max())) * 1.02]
    axes[0].plot(lim, lim, color=INK2, lw=1, ls="--")
    axes[0].set(title="kcal predicted from macros vs. label", xlabel="label kcal", ylabel="predicted kcal",
                xlim=lim, ylim=lim)
    axes[1].hist(resid / y.clip(lower=1), bins=80, range=(-0.5, 0.5), color=BLUE, edgecolor=SURFACE, linewidth=0.4)
    axes[1].set(title="relative residual (label - predicted) / label", xlabel="relative residual", ylabel="dishes")
    path = save(fig, "kcal_regression.png")

    stats = {"params": ols.params.to_dict(), "r2": ols.rsquared, "n": len(d),
             "mape": float((resid.abs() / y).median()), "plates": d.dish_id.map(plates).nunique()}
    lines = [
        "## 3. kcal ~ protein + carbs + fat (no intercept)", "",
        f"OLS on {len(d)} dishes (statsmodels). R² (uncentered, as usual without intercept) = {ols.rsquared:.5f}; "
        f"median |relative residual| = {stats['mape']:.2%}.", "",
        tab.to_markdown(), "",
        f"![regression]({path})", "",
    ]
    return lines, stats


def sample_grid(dishes: pd.DataFrame) -> list[str]:
    picks = dishes[dishes.split == "train"].sample(4, random_state=0)
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.4))
    for j, (_, r) in enumerate(picks.iterrows()):
        folder = RAW / "imagery/realsense_overhead" / r.dish_id
        axes[0, j].imshow(Image.open(folder / "rgb.png"))
        depth = np.asarray(Image.open(folder / "depth_raw.png")).astype(float) / 10_000
        depth[depth == 0] = np.nan
        # fixed range around the table plane; far outliers (up to ~6.5 m) would wash it out
        im = axes[1, j].imshow(depth, cmap="Blues_r", vmin=0.25, vmax=0.45)
        axes[0, j].set_title(f"{r.dish_id}\n{r.total_kcal:.0f} kcal, {r.total_mass_g:.0f} g, {r.num_ingrs} ingr.",
                             fontsize=8, loc="center")
        fig.colorbar(im, ax=axes[1, j], fraction=0.04, label="m")
        for ax in axes[:, j]:
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    path = save(fig, "samples_rgb_depth.png")
    return ["## 4. What the model sees", "",
            "Overhead RGB (top) and raw depth in metres (bottom, white = invalid/zero; colour clipped "
            "to 0.25-0.45 m, since raw values reach ~6.5 m despite the README's 0.4 m cap). "
            "Note that neighbouring plates and trays are often in frame.", "",
            f"![samples]({path})", ""]


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    dishes, ingrs, plates = load()
    table = pd.read_parquet(PROC / "ingredients.parquet")
    counts = dishes.split.value_counts().to_dict()
    lines = [
        "# Nutrition5k overhead subset: exploratory analysis", "",
        f"Population: {len(dishes)} dishes with metadata and usable overhead RGB-D "
        f"(train {counts.get('train', 0)}, val {counts.get('val', 0)}, test {counts.get('test', 0)}). "
        "Generated by `scripts/eda.py`. See also `metadata_validation.md`, `integrity.md`, `splits.md`.", "",
    ]
    lines += dish_distributions(dishes)
    lines += ingredient_frequency(ingrs, table)
    reg_lines, stats = macro_regression(dishes, plates)
    lines += reg_lines
    notes = REPORTS / "eda_notes.md"  # hand-written interpretation, kept across re-runs
    if notes.exists():
        lines += [notes.read_text().strip(), ""]
    lines += sample_grid(dishes)
    (REPORTS / "eda.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(stats)


if __name__ == "__main__":
    main()
