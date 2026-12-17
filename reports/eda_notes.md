### Why the coefficients are not exactly 4 / 4 / 9

The fit is excellent (R² 0.993, median error ~4%), and carbs (3.93) land on 4. Protein comes out
high (4.42) and fat low (7.89). Four effects, roughly in order of importance:

1. **Collinearity between fat and protein** (r = 0.66 at the dish level: meat, cheese and eggs
   bring both). OLS can trade one coefficient against the other at little cost, so part of fat's
   energy is credited to protein. The same regression on the 200 ingredients' *per-gram*
   densities (independent foods, less collinear) gives **4.10 / 3.80 / 8.74**, much closer to Atwater.
2. **Outliers with leverage.** One train dish has 2,991 g of white rice (3,943 kcal), almost
   certainly a label error (probably 29.91 g). A robust (Huber) fit moves fat to 8.52.
3. **The densities are USDA values, not 4/4/9.** USDA uses food-specific Atwater factors (e.g.
   fat ≈ 8.4–8.8 kcal/g in many foods, carbs ≈ 3.6 in vegetables). Carbs include fibre
   (~2 kcal/g), which pulls herbs and vegetables down (spinach, mushroom, oregano: 0.75–0.8× of 4/4/9).
4. **Energy that isn't in the three macros.** Wine gets its kcal from alcohol (7.6–7.9× what its
   macros predict). One table entry looks wrong: `fish` = 0.90 kcal/g vs 1.91 from its own macros.

Takeaway for the project: **don't compute kcal from predicted macros with 4/4/9.** Use
grams × the table's kcal/g directly. That's exactly how the labels were generated
(per-ingredient kcal matches grams × density in 100% of rows; see `metadata_validation.md`).

The "clustered by plate" CIs are wider than the plain OLS CIs (carbs: ±0.16 vs ±0.04) because
incremental scans of the same plate are near-copies, not independent observations. With plain
OLS we'd be overconfident.

### Label quirks worth knowing before Model A

- **Invisible ingredients are labelled.** The ingredient lists look recipe-derived (fractional
  grams like 25.945946 g). Salt is in 1,027/2,340 train dishes at a median of 0.33 g, and ~30
  ingredients have a median below 2 g (herbs, pepper, garlic, butter, oil drizzle...). A photo
  can't show these.
- `deprecated` (4 ingredient ids, ~143 g each, unknown food) appears in 20 train / 3 val / 8 test
  dishes. `plate only` (an empty plate, 0 kcal) appears in 1 train / 1 test dish.
- Ingredients in val/test never seen in train: val {baby carrots, pasta salad}, test
  {bread (1 dish), tuna salad (5 dishes, 1.2% of test grams)}.
