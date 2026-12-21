"""Nutrients per gram for a food name typed by the user (the photo tool's lookup).

The table is every generic food of the Smart24Food database (1,057 foods with Argentine composition
data, not only the 570 with photos), their synonyms ("Huevo duro" -> "Huevo de gallina, entero,
hervido"), and the Nutrition5k ingredients (English). Branded products and fast-food items are left
out (brand names in the name, or the fast-food/supplement categories).

Score of a candidate name for a query: SigLIP 2 text similarity + how many of the query's words it
has - how many words it adds that the query didn't ask for (preparation words like "hervido" count
little, "crudo" not at all, so the plain food wins when no preparation is given) - a large penalty for
dry/powder forms not asked for (powdered mash has ~4x the kcal per gram of the real one) + a bonus
when both start with the same word. So "tomate" picks "Tomate en cubos crudo" over "Salsa de tomate
para pizza".
"""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from food_nutrition.model_b.text_queries import encode, vocab

DB = Path("data/raw/smart24food/app_assets/data/DB_sMARt24Food.db")
CACHE = Path("data/cache/text_siglip2_food_table.npy")
NUTR = ["kcal", "fat_g", "carb_g", "protein_g"]
DROP_CATEGORIES = {"Alimentos de locales de comidas rápidas", "Suplementos nutricionales"}
# categories where many names carry a brand ("Agua saborizada Aquarius", "Alfajor ... tipo Tofi")
BRAND_PRONE = {"Golosinas y chocolates", "Bebidas alcohólicas y energizantes", "Bebidas con azúcar", "Bebidas sin azúcar",
               "Caldos y sopas industriales", "Postres industriales  y helados", "Snacks salados", "Yogures"}
STOP = {"de", "del", "con", "y", "a", "al", "la", "el", "los", "las", "en", "para", "sin", "o", "u", "tipo", "un", "una"}
# preparation/cut words: a candidate may have them without being "something else"
NEUTRAL = {"crudo", "cruda", "crudos", "crudas", "hervido", "hervida", "hervidos", "hervidas", "entero", "entera",
           "hoja", "picado", "picada", "cubos", "fresco", "fresca", "frescos", "listo", "lista", "tomar", "consumir",
           "preparado", "preparada", "cocido", "cocida", "horno", "parrilla", "filet", "media", "medio", "presa",
           "rodaja", "rodajas", "promedio", "natural", "fluida", "sal", "aceite", "artesanal", "carne", "vacuna",
           "piel", "fortificado", "fortificados", "fortificada", "peso", "desgranado", "gallina", "rebozado", "rebozada",
           "frito", "frita", "asado", "asada", "salteado", "salteada", "plancha"}
DEFAULT = {"crudo", "cruda"}  # what an unqualified name means
DRY = {"polvo", "deshidratado", "deshidratada", "instantaneo", "concentrado", "extracto", "diluir", "preparar", "premezcla"}


def norm_words(text: str) -> list[str]:
    """Lowercase, no accents, no stop words, crude stem: no plural, no final vowel, so "tomates" =
    "tomate", "asado" = "asada", "nueces" = "nuez"."""
    t = unicodedata.normalize("NFKD", str(text).lower())
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    out = []
    for w in re.findall(r"[a-z]+", t):
        if w in STOP or len(w) < 2:
            continue
        if w.endswith("ces") and len(w) > 4:
            w = w[:-3] + "z"
        elif w.endswith("s") and len(w) > 3:
            w = w[:-1]
        if len(w) > 4 and w[-1] in "aeiou":
            w = w[:-1]
        out.append(w)
    return out


def _branded(name: str) -> bool:
    """A capitalised word after the first one, outside parentheses and not an acronym (SIN TACC)."""
    words = re.sub(r"\([^)]*\)", " ", name).split()[1:]
    return any(w[0].isupper() and not w.isupper() for w in words if w[:1].isalpha())


def atlas_foods() -> pd.DataFrame:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    foods = pd.read_sql("""select a.IdAlimento id, trim(a.Nombre) food, a.IdCQAlimento cq,
        (select group_concat(c.Nombre, '|') from ClasificacionesAlimentos ca join Clasificaciones c using(IdClasificacion)
         where ca.IdAlimento = a.IdAlimento) cats from Alimentos a""", con)
    # per 100 g: 1 energy (kcal), 3 protein, 4 total fat, 15 available carbohydrates
    nut = pd.read_sql("select IdCQAlimento cq, IdNutriente nid, Valor v from NutrientesAlimentosCQ "
                      "where IdNutriente in (1, 3, 4, 15)", con).groupby(["cq", "nid"]).v.first().unstack() / 100
    for nid, col in ((1, "kcal"), (4, "fat_g"), (15, "carb_g"), (3, "protein_g")):
        foods[col] = foods.cq.map(nut[nid])
    # grams of one unit (huevo, rodaja, empanada...): the medium unit, else the mean of small and large
    units = pd.read_sql("""select ar.IdAlimento id, u.Nombre size, r.Cantidad g from AlimentoRaciones ar
        join Raciones r using(IdRacion) join Utensilios u using(IdUtensilio)
        where u.Nombre in ('Unidad chica', 'Unidad mediana', 'Unidad grande')""", con)
    unit = units.groupby("id").apply(lambda d: d.g[d["size"] == "Unidad mediana"].mean()
                                     if (d["size"] == "Unidad mediana").any() else d.g.mean(), include_groups=False)
    foods["unit_g"] = foods.id.map(unit)
    syn = pd.read_sql("select IdAlimento id, trim(Sinonimo) name from Sinonimos", con)
    cats = foods.cats.fillna("").str.split("|").map(set)
    drop = cats.map(lambda c: bool(c & DROP_CATEGORIES)) | (cats.map(lambda c: bool(c & BRAND_PRONE)) & foods.food.map(_branded))
    foods = foods[~drop & foods.kcal.notna()]
    syn = syn[~syn.name.str.startswith("Tipo") & ~syn.name.map(_branded) & syn.id.isin(foods.id)]
    rows = pd.concat([foods.assign(name=foods.food), syn.merge(foods.drop(columns="cats"), on="id")])
    return rows.assign(source="atlas")[["name", "food", "source", *NUTR, "unit_g"]]


def table() -> pd.DataFrame:
    """One row per searchable name: name, food (what is shown), source, nutrients per gram, grams of one
    unit (atlas foods sold or served by the unit; NaN otherwise)."""
    v = vocab().drop_duplicates("name")
    v = v[v.kcal_per_g.notna() & ~v.name.isin(["plate only", "deprecated"])]
    n5k = pd.DataFrame({"name": v.name, "food": v.name, "source": "nutrition5k", "kcal": v.kcal_per_g,
                        "fat_g": v.fat_per_g, "carb_g": v.carb_per_g, "protein_g": v.protein_per_g})
    return pd.concat([atlas_foods(), n5k]).drop_duplicates(["name", "source"]).reset_index(drop=True)


def _normed(ws: set[str]) -> set[str]:
    return {x for w in ws for x in norm_words(w)}


class Lookup:
    def __init__(self, w_cover: float = 0.3, w_extra: float = 0.3, w_head: float = 0.1, w_neutral: float = 0.1,
                 w_dry: float = 0.3):
        self.t = table()
        if CACHE.exists() and len(E := np.load(CACHE)) == len(self.t):
            self.E = E
        else:
            self.E = encode(self.t.name.tolist())
            np.save(CACHE, self.E)
        self.words = [norm_words(n) for n in self.t.name]
        self.w_cover, self.w_extra, self.w_head, self.w_neutral, self.w_dry = w_cover, w_extra, w_head, w_neutral, w_dry
        self.neutral, self.default, self.dry = _normed(NEUTRAL), _normed(DEFAULT), _normed(DRY)

    def scores(self, query: str, q_emb: np.ndarray | None = None) -> np.ndarray:
        q_emb = encode([query])[0] if q_emb is None else q_emb
        qw = norm_words(query)
        qs = set(qw)
        cover, extra, neutral, dry = (np.zeros(len(self.words)) for _ in range(4))
        for i, w in enumerate(self.words):
            ws = set(w)
            added = ws - qs - self.default
            # preparation words in the query count less than what the food is
            qn = qs & self.neutral
            cover[i] = (len((qs - qn) & ws) + 0.3 * len(qn & ws)) / max(len(qs - qn) + 0.3 * len(qn), 1e-6)
            extra[i] = len(added - self.neutral) / max(len(ws), 1)
            neutral[i] = len(added & self.neutral) / max(len(ws), 1)
            dry[i] = bool(added & self.dry)
        head = np.array([bool(qw and w and w[0] == qw[0]) for w in self.words], dtype=float)
        return (self.E @ q_emb + self.w_cover * cover - self.w_extra * extra - self.w_neutral * neutral
                - self.w_dry * dry + self.w_head * head)

    def match(self, query: str, k: int = 3, q_emb: np.ndarray | None = None) -> pd.DataFrame:
        """Best k different foods for the query (synonyms collapse onto their food)."""
        s = self.scores(query, q_emb)
        out = self.t.assign(score=s).sort_values("score", ascending=False).drop_duplicates(["food", "source"])
        return out.head(k).reset_index(drop=True)

    def find(self, name: str) -> pd.Series:
        """A food the user picked by name: exact (case-insensitive) if it exists, else the best match."""
        exact = self.t[self.t.food.str.lower() == name.strip().lower()]
        return exact.iloc[0] if len(exact) else self.match(name, 1).iloc[0]
