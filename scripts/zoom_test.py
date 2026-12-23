"""Does the model read size from pixels? Grams for the same atlas photo shot "closer" or "farther".

Atlas photos were all taken with one fixed studio setup, so a model trained on them can only have
learned "this many pixels of food = this many grams" at that one scale. Here each held-out atlas photo
(foods never trained on; model runs/combined_v2/base_s0, no absent-food training, like the app's) is
zoomed: s > 1 crops the centre (camera closer), s < 1 pads with the photo's border colour (farther).
If the model reads size from pixels, grams should grow about like s^2 (area) or s^3 (volume).

    uv run scripts/zoom_test.py   -> reports/zoom_test.md, reports/zoom_test.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from food_nutrition import atlas
from food_nutrition.infer import Estimator
from food_nutrition.model_a.data import split_ids

RUN = Path("runs/combined_v2/base_s0")
ZOOMS = [0.6, 0.8, 1.0, 1.25, 1.5, 2.0]
OUT = Path("reports")


def zoom(im: Image.Image, s: float) -> Image.Image:
    """Same 4:3 framing as the model's crop, as if shot s times closer (s > 1) or farther (s < 1)."""
    im = im.convert("RGB")
    w, h = im.size
    cw, ch = (h * 4 / 3, h) if w / h > 4 / 3 else (w, w * 3 / 4)
    if s >= 1:
        zw, zh = cw / s, ch / s
        x0, y0 = (w - zw) / 2, (h - zh) / 2
        return im.crop((round(x0), round(y0), round(x0 + zw), round(y0 + zh)))
    x0, y0 = (w - cw) / 2, (h - ch) / 2
    base = im.crop((round(x0), round(y0), round(x0 + cw), round(y0 + ch)))
    a = np.asarray(base)
    border = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)])
    canvas = Image.new("RGB", (round(cw / s), round(ch / s)), tuple(int(v) for v in np.median(border, 0)))
    canvas.paste(base, ((canvas.width - base.width) // 2, (canvas.height - base.height) // 2))
    return canvas


def predict() -> pd.DataFrame:
    est = Estimator(RUN)
    p = atlas.portions().set_index("image").loc[split_ids("val_atlas")].reset_index()
    rows = []
    for r in p.itertuples():
        with Image.open(atlas.ROOT / r.image) as im:
            im.load()
            for s in ZOOMS:
                items, _ = est.grams(zoom(im, s), [r.food])
                rows.append({"image": r.image, "food": r.food, "utensil": r.utensil, "true_g": r.grams,
                             "zoom": s, "pred_g": items[0].grams})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "zoom_test.csv", index=False)
    return df


def main() -> None:
    csv = OUT / "zoom_test.csv"
    df = pd.read_csv(csv) if csv.exists() else predict()
    n = df.image.nunique()
    base = df[df.zoom == 1].set_index("image").pred_g
    df["ratio"] = df.pred_g / df.image.map(base)
    agg = df.groupby("zoom").apply(lambda d: pd.Series({
        "gramos / gramos a escala original (mediana)": d.ratio.median(),
        "si leyera área (s²)": d.name ** 2,
        "si leyera volumen (s³)": d.name ** 3,
        "%MAE contra el peso real": (d.pred_g - d.true_g).abs().sum() / d.true_g.sum()}), include_groups=False)
    by_utensil = df[df.zoom.isin([0.6, 2.0])].groupby(["utensil", "zoom"]).ratio.median().unstack().round(2)
    lines = ["# Zoom test: does the model read size from pixels?", "",
             f"{n} held-out atlas photos (foods never trained on), model `{RUN}`, query = the atlas name.", "",
             agg.round(3).to_markdown(), "", "Median ratio by utensil (zoom 0.6 and 2):", "",
             by_utensil.to_markdown(), ""]
    (OUT / "zoom_test.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
