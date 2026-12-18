"""Exploration of the Smart24Food Atlas (Universidad Adventista del Plata, CC BY 4.0 original material).

Source: the Windows build of the atlas app (assets extracted, nothing executed) into
data/raw/smart24food/app_assets/{data/DB_sMARt24Food.db, images/}. The database is byte-identical to the
one the web app serves.

    uv run scripts/explore_smart24food.py
-> data/processed/smart24food_portions.parquet (one row per unique photo), reports/smart24food.md,
   reports/figures/smart24food_*.png
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path("data/raw/smart24food/app_assets")
REPORT, FIG = Path("reports"), Path("reports/figures")
# categories whose photos are mostly packaged/branded products: not relicensed under CC BY 4.0
BRANDED = {"Golosinas y chocolates", "Alimentos de locales de comidas rápidas", "Bebidas alcohólicas y energizantes",
           "Bebidas con azúcar", "Bebidas sin azúcar", "Suplementos nutricionales", "Caldos y sopas industriales",
           "Postres industriales  y helados", "Snacks salados", "Yogures"}
SPOONS = {"Cuchara sopera", "Cuchara tipo postre", "Cuchara tipo té", "Cuchara tipo café", "Cucharón chico",
          "Cucharón grande"}


def load() -> pd.DataFrame:
    con = sqlite3.connect(f"file:{ROOT / 'data/DB_sMARt24Food.db'}?mode=ro", uri=True)
    df = pd.read_sql("""
        select a.IdAlimento food_id, a.Nombre food, a.IdCQAlimento cq_id, a.EsLiquido liquid, u.Nombre utensil,
               r.IdRacion portion_id, r.Cantidad grams, r.ImagenPorcionHD image,
               (select group_concat(c.Nombre, '|') from ClasificacionesAlimentos ca
                join Clasificaciones c using(IdClasificacion) where ca.IdAlimento = a.IdAlimento) categories
        from Alimentos a join AlimentoRaciones ar using(IdAlimento) join Raciones r using(IdRacion)
        join Utensilios u using(IdUtensilio)""", con)
    # per 100 g: 1 energy (kcal), 3 protein, 4 total fat, 15 available carbohydrates
    nut = pd.read_sql("select IdCQAlimento cq_id, IdNutriente nid, Valor v from NutrientesAlimentosCQ "
                      "where IdNutriente in (1, 3, 4, 15)", con)
    nut = nut.groupby(["cq_id", "nid"]).v.first().unstack() / 100
    for nid, col in ((1, "kcal_per_g"), (3, "protein_per_g"), (4, "fat_per_g"), (15, "carb_per_g")):
        df[col] = df.cq_id.map(nut[nid])
    df["image"] = df.image.str.replace("assets/images/", "", regex=False)
    return df


def main() -> None:
    df = load()
    df["exists"] = df.image.map(lambda f: (ROOT / "images" / f).exists())
    cats = df.categories.fillna("").str.split("|")
    df["branded"] = cats.map(lambda c: bool(set(c) & BRANDED))
    df["recipe"] = cats.map(lambda c: "Recetas estandarizadas" in c)

    # one row per unique photo: grams are the same for every food sharing it (checked below)
    per_img = df.groupby("image").agg(grams=("grams", "first"), n_grams=("grams", "nunique"),
                                      foods=("food", lambda s: sorted(set(s))), n_foods=("food", "nunique"),
                                      food_id=("food_id", "min"), utensil=("utensil", "first"),
                                      branded=("branded", "any"), recipe=("recipe", "any"), exists=("exists", "all"),
                                      kcal_per_g=("kcal_per_g", "mean"), protein_per_g=("protein_per_g", "mean"),
                                      fat_per_g=("fat_per_g", "mean"), carb_per_g=("carb_per_g", "mean"),
                                      liquid=("liquid", "max")).reset_index()
    assert (per_img.n_grams == 1).all(), "a photo with two different weights"
    per_img["food"] = per_img.foods.str[0]
    # series = same representative food + utensil, several weights
    per_img["series"] = per_img.food + " | " + per_img.utensil
    per_img["series_len"] = per_img.groupby("series").grams.transform("nunique")

    sizes = []
    for f in per_img.image:
        with Image.open(ROOT / "images" / f) as im:
            sizes.append((im.width, im.height, im.mode))
    per_img[["width", "height", "mode"]] = pd.DataFrame(sizes, index=per_img.index)

    usable = per_img[~per_img.branded & ~per_img.utensil.isin(SPOONS) & per_img.exists]
    series = usable[usable.series_len >= 3]
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    per_img.drop(columns=["foods"]).assign(foods=per_img.foods.str.join(" ; ")).to_parquet(
        "data/processed/smart24food_portions.parquet", index=False)

    # figures: a portion series, and a sample of dishes
    FIG.mkdir(parents=True, exist_ok=True)

    def strip(files: list[str], titles: list[str], path: Path, h: int = 220) -> None:
        ims = []
        for f in files:
            im = Image.open(ROOT / "images" / f).convert("RGB")
            ims.append(im.resize((int(im.width * h / im.height), h)))
        from PIL import ImageDraw
        W = sum(i.width for i in ims) + 6 * (len(ims) - 1)
        canvas = Image.new("RGB", (W, h + 24), "white")
        x = 0
        for im, t in zip(ims, titles):
            canvas.paste(im, (x, 24))
            ImageDraw.Draw(canvas).text((x + 4, 4), t, fill="black")
            x += im.width + 6
        canvas.save(path)

    examples = {}
    for name in ("Tarta de jamón y queso | Plato playo grande", "Guiso con carne y cereales | Plato hondo",
                 "Ensalada rusa | Plato playo grande"):
        s = usable[usable.series == name].sort_values("grams")
        if len(s):
            out = FIG / f"smart24food_series_{len(examples)}.png"
            strip(s.image.tolist(), [f"{g:g} g" for g in s.grams], out)
            examples[name] = out.name
    singles = usable[usable.food.str.contains("Milanesa|Empanada|Bife|Pizza|Ñoqui|Asado", case=False)].drop_duplicates("image")
    if len(singles):
        strip(singles.image.head(6).tolist(), [f"{f[:28]} {g:g} g" for f, g in zip(singles.food.head(6), singles.grams.head(6))],
              FIG / "smart24food_dishes.png")

    by_ut = per_img.groupby("utensil").agg(photos=("image", "size"), usable=("image", lambda s: s.isin(usable.image).sum())) \
        .sort_values("photos", ascending=False)
    recipes = usable[usable.recipe].groupby("series").grams.apply(lambda g: ", ".join(f"{x:g}" for x in sorted(g)))
    lines = [
        "# Smart24Food Atlas: what is in it (exploration)", "",
        "Source: Smart24Food Atlas, Universidad Adventista del Plata (Contreras-Guillén et al., PLoS One 2026,",
        "doi 10.1371/journal.pone.0359331). Original material under CC BY 4.0",
        "(https://smart24food.uap.edu.ar/atlas/license/es.html); photos of branded products are not relicensed.",
        "Data taken from the Windows build of the app (assets only, nothing executed); its database is",
        "byte-identical to the web app's.", "",
        "## Size", "",
        f"- {len(df)} (food, portion) rows over {df.food_id.nunique()} foods; **{len(per_img)} unique photos**,",
        f"  all present on disk: {per_img.exists.all()}; every photo has a single weight in grams (no conflicts).",
        f"- Photos shared by several foods (same image, e.g. one empanada for 11 fillings): "
        f"{(per_img.n_foods > 1).sum()} photos used by {per_img[per_img.n_foods > 1].n_foods.sum()} foods.",
        f"- Resolution: {per_img.width.median():.0f} x {per_img.height.median():.0f} px (median); modes "
        f"{per_img['mode'].value_counts().to_dict()}.",
        f"- Weights: median {per_img.grams.median():g} g, range {per_img.grams.min():g}-{per_img.grams.max():g} g.",
        f"- Energy density available for {per_img.kcal_per_g.notna().mean():.0%} of photos.", "",
        "## What we can use", "",
        f"- Excluded: branded categories ({per_img.branded.sum()} photos) and spoon/ladle shots "
        f"({per_img.utensil.isin(SPOONS).sum()} photos: a utensil cut out on white, not a plate).",
        f"- **Usable photos: {len(usable)}**, of {usable.food_id.nunique()} representative foods.",
        f"- **Portion series** (same food and utensil, >= 3 weights): **{series.series.nunique()} series, "
        f"{len(series)} photos**. Standardized recipes among them: {usable[usable.recipe].series.nunique()}.", "",
        "Photos by utensil:", "", by_ut.to_markdown(), "",
        "## Standardized recipes (Argentine dishes) with their portion weights (g)", "",
        recipes.to_frame("grams").to_markdown(), "",
        "## Examples", "",
        *[f"{k}:\n\n![series](figures/{v})\n" for k, v in examples.items()],
        "Single-unit dishes:", "", "![dishes](figures/smart24food_dishes.png)", "",
    ]
    (REPORT / "smart24food.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:30]))


if __name__ == "__main__":
    main()
