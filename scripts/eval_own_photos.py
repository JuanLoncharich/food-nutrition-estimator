"""Evaluate the photo tool on your own weighed plates (protocol: docs/SET_PROPIO.md).

    data/own/pesadas.csv     plato,comida,gramos[,notas]   one row per weighed food
    data/own/fotos/<plato>_<tag>.jpg                       any number of photos per plate (tag: arriba, 45...)

    uv run scripts/eval_own_photos.py [--dir data/own]
-> <dir>/resultados.csv (one row per food and photo), <dir>/resultados.md (summary)

Everything stays in data/own (gitignored: the photos are yours). Compared with a "typical portion"
baseline: the median grams of the matched food in the training data, i.e. what you would guess
without looking at the photo. The model is only useful where it beats that.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from food_nutrition import atlas
from food_nutrition.infer import Estimator, open_photo
from food_nutrition.model_b.text_queries import build_text_targets, vocab

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def load_set(d: Path) -> tuple[pd.DataFrame, dict[str, list[Path]]]:
    w = pd.read_csv(d / "pesadas.csv", dtype={"plato": str})
    w["comida"] = w.comida.str.strip()
    bad = w[w.gramos.isna() | (w.gramos <= 0)]
    if len(bad):
        raise SystemExit(f"rows without positive grams:\n{bad}")
    photos = {}
    for plate in w.plato.unique():
        found = sorted(p for p in (d / "fotos").glob(f"{plate}*") if p.suffix.lower() in PHOTO_EXT
                       and (p.stem == plate or p.stem.startswith(f"{plate}_")))
        if not found:
            print(f"warning: no photos for plate {plate}")
        photos[plate] = found
    return w, photos


def typical_grams() -> dict[str, float]:
    """Median grams per stored food, keyed as infer.Item.nutrients_from ("name (source)")."""
    out = {f"{f} (atlas)": float(g) for f, g in atlas.portions().groupby("food").grams.median().items()}
    t, names = build_text_targets("train"), vocab().name.tolist()
    m = (t.q_idx >= 0) & (t.q_idx < len(names)) & (t.grams > 0)
    s = pd.Series(t.grams[m]).groupby(t.q_idx[m]).median()
    out |= {f"{names[q]} (nutrition5k)": float(g) for q, g in s.items()}
    return out


def score(df: pd.DataFrame, pred: str) -> dict:
    """Per food: %MAE (sum |err| / sum true), median |err|/true, share within ±25%;
    per photo: visible total grams and kcal %MAE."""
    ape = (df[pred] - df.real_g).abs() / df.real_g
    plate = df.assign(kp=df[pred] * df.kcal_g, kr=df.real_g * df.kcal_g).groupby("foto")[[pred, "real_g", "kp", "kr"]].sum()
    return {"comidas": len(df), "%MAE gramos": (df[pred] - df.real_g).abs().sum() / df.real_g.sum(),
            "mediana error": float(ape.median()), "dentro ±25%": float((ape <= 0.25).mean()),
            "sesgo (mediana pred/real-1)": float((df[pred] / df.real_g - 1).median()),
            "fotos": len(plate), "%MAE total plato": (plate[pred] - plate.real_g).abs().sum() / plate.real_g.sum(),
            "%MAE kcal plato": (plate.kp - plate.kr).abs().sum() / plate.kr.sum()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("data/own"))
    d = ap.parse_args().dir
    w, photos = load_set(d)
    est, typical = Estimator(), typical_grams()
    rows = []
    for plate, group in w.groupby("plato", sort=False):
        foods = group.comida.tolist()
        for photo in photos[plate]:
            items, hidden = est.grams(open_photo(photo), foods)
            tag = photo.stem[len(plate) + 1:] or "-"
            for it, real in zip(items, group.gramos):
                rows.append({"plato": plate, "foto": photo.name, "tag": tag, "comida": it.query, "real_g": float(real),
                             "pred_g": it.grams, "tipico_g": typical.get(it.nutrients_from, np.nan),
                             "kcal_g": float(np.nan_to_num(it.per_g[0])), "nutrientes_de": it.nutrients_from,
                             "invisible_g": hidden})
    df = pd.DataFrame(rows)
    df["error_%"] = 100 * (df.pred_g - df.real_g) / df.real_g
    df.round(2).to_csv(d / "resultados.csv", index=False)

    base = df.dropna(subset=["tipico_g"])
    summary = pd.DataFrame({"modelo": score(df, "pred_g"), "porción típica (sin mirar la foto)": score(base, "tipico_g"),
                            "modelo, mismas comidas que la típica": score(base, "pred_g")})
    by_tag = pd.DataFrame({t: score(g, "pred_g") for t, g in df.groupby("tag")}) if df.tag.nunique() > 1 else None
    lines = ["# Set propio: modelo vs balanza", "",
             f"{w.plato.nunique()} platos, {len(df)} comidas×foto. Detalle en `resultados.csv`.", "",
             summary.round(3).to_markdown(), ""]
    if by_tag is not None:
        lines += ["## Por tipo de foto", "", by_tag.round(3).to_markdown(), ""]
    worst = df.reindex(df["error_%"].abs().sort_values(ascending=False).index).head(10)
    lines += ["## Peores 10", "", worst[["foto", "comida", "real_g", "pred_g", "tipico_g", "error_%", "nutrientes_de"]]
              .round(1).to_markdown(index=False), ""]
    (d / "resultados.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
