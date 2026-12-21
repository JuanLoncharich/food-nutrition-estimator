"""Nutrient lookup by name: old (foods with photos, similarity + word bonus) vs new (food_table.Lookup).

Each case is a name as a person would type it and a regex for the acceptable answers (case-insensitive).
TUNE was used to choose the weights; CHECK was written at the same time and never looked at while tuning.
Three patterns were widened after the first run because they rejected right answers ("Tostadas
integrales", "Queso Cremoso", "Pollo sin piel horno/parrilla"); they are marked "# widened".

    uv run scripts/eval_food_lookup.py            -> reports/food_lookup.md
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from food_nutrition.food_table import Lookup
from food_nutrition.model_b import combined as C
from food_nutrition.model_b.text_queries import encode

TUNE = {
    "café con leche": r"^Café con leche", "huevo picado": r"^Huevo de gallina, entero", "huevo duro": r"^Huevo de gallina, entero",
    "tomate": r"^Tomate.*crud|^tomato", "fideos con huevo": r"^Fideos frescos, al huevo", "fideos": r"^Fideos",
    "fideos fríos con mayonesa": r"^Fideos", "milanesa de carne": r"^Milanesa de carne", "pechuga de pollo a la plancha": r"[Pp]echuga",
    "lechuga": r"^Lechuga", "palta": r"^Palta|avocado", "tostadas de pan integral": r"^(Pan|Tostadas).*(integral|salvado)",  # widened
    "zanahoria rallada": r"^Zanahoria rallada", "choclo asado": r"^Choclo|corn", "carne asada": r"^Carne vacuna|steak|beef",
    "filet de merluza rebozado": r"[Mm]erluza|fish", "torta de chocolate": r"chocolate cake|Bizcochuelo|brownie",
    "salsa de tomate": r"[Ss]alsa de tomate|tomato sauce", "arroz blanco": r"^Arroz blanco", "puré de papa": r"[Pp]ur[ée] de papa|mashed potato",
    "empanada de carne": r"^Empanada con relleno de carne", "mate cocido": r"^Mate cocido", "medialuna": r"Medialuna",
    "dulce de leche": r"^Dulce de leche$", "banana": r"^Banana$", "manzana": r"^Manzana", "ensalada de lechuga y tomate": r"^Ensalada de tomate, lechuga",
    "cebolla salteada": r"^Cebolla.*salteada", "espinaca": r"^Espinaca", "lentejas": r"^Lentejas, hervidas",
}
CHECK = {
    "asado de tira": r"Asado|[Tt]ira", "pollo al horno": r"^(Carne de )?pollo.*horno",  # widened "papas fritas": r"[Pp]apa.*frit|french fries",
    "arroz con leche": r"^Arroz con leche$", "queso cremoso": r"^Queso cremoso",  # widened (case) "pan francés": r"^Pan francés",
    "yogur": r"^Yogur", "leche": r"^Leche", "ravioles": r"^Ravioles", "ñoquis": r"^Ñoquis", "chorizo": r"[Cc]horizo",
    "vacío": r"Vacío", "guiso de lentejas": r"^Guiso con legumbres|^Lentejas", "pizza de muzzarella": r"^Pizza",
    "flan": r"^Flan", "galletitas de agua": r"^Galletitas de agua", "huevo frito": r"^Huevo frito", "pescado": r"[Mm]erluza|[Pp]escado|fish",
    "hamburguesa": r"^Hamburguesa de carne", "nueces": r"[Nn]uez|walnut",
}


def words(text: str) -> set[str]:
    return {w for w in text.lower().replace(",", " ").replace("/", " ").split() if len(w) >= 3}


def old_lookup():
    """infer.py before this change: canonical names of the photo foods only."""
    rows = C.nutrient_rows()
    known = rows[rows.kcal.notna() & ~rows.name.isin(C.NOT_FOOD)]
    T = C.text_table()[known.q.to_numpy()]
    def pick(query: str, q_emb: np.ndarray) -> str:
        qw = words(query)
        bonus = np.array([len(qw & words(n)) / max(len(qw), 1) for n in known.name])
        return known.name.iloc[int(np.argmax(T @ q_emb + 0.1 * bonus))]
    return pick


def main() -> None:
    lk, old = Lookup(), old_lookup()
    rows = []
    for split, cases in (("tune", TUNE), ("check", CHECK)):
        E = encode(list(cases))
        for (q, pat), e in zip(cases.items(), E):
            m = lk.match(q, 3, e)
            o = old(q, e)
            rows.append({"set": split, "query": q, "old": o, "old ok": bool(re.search(pat, flags=re.I, string=o)), "new": m.food[0],
                         "new ok": bool(re.search(pat, flags=re.I, string=m.food[0])), "new top-3 ok": any(re.search(pat, flags=re.I, string=f) for f in m.food)})
    df = pd.DataFrame(rows)
    acc = df.groupby("set", sort=False)[["old ok", "new ok", "new top-3 ok"]].mean()
    lines = ["# Nutrient lookup by food name", "",
             f"Old: {len(C.nutrient_rows())} stored names (foods with photos). New: {len(lk.t)} names "
             "(all generic Smart24Food foods + synonyms + Nutrition5k). `tune` chose the weights; `check` was not used.", "",
             acc.round(2).to_markdown(), "", df.to_markdown(index=False), ""]
    Path("reports/food_lookup.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
