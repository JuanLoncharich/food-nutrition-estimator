# How many weighed examples does a new food need? (plan v2, step 1b, val)

Same setup as `unseen_ingredients.md`. Each held-out ingredient gets its label back in n train dishes
(nested sets, fixed order per ingredient); in its other train dishes it stays unlabelled. n = 0 is the
held-out run, "all" the control (median 52 train dishes per ingredient). Mean of 3 folds x 2 seeds.
Ingredients with fewer train dishes than n get all of them.

| labelled train dishes per new food   | grams %MAE (new foods)   | kcal %MAE (new foods)   | dishes with a new food: mass / kcal %MAE   | new foods within 10 pts of control   |
|:-------------------------------------|:-------------------------|:------------------------|:-------------------------------------------|:-------------------------------------|
| 0                                    | 51.1% ± 10.4%            | 48.1%                   | 17.9% / 17.5%                              | 31%                                  |
| 1                                    | 48.9% ± 7.6%             | 46.4%                   | 17.7% / 18.1%                              | 35%                                  |
| 5                                    | 41.9% ± 7.5%             | 39.9%                   | 15.9% / 16.6%                              | 55%                                  |
| 10                                   | 38.8% ± 6.0%             | 36.4%                   | 14.7% / 15.5%                              | 66%                                  |
| 20                                   | 38.5% ± 8.0%             | 34.3%                   | 14.6% / 15.4%                              | 73%                                  |
| all (control)                        | 27.6% ± 4.6%             | 24.5%                   | 12.8% / 13.2%                              | -                                    |

![curve](figures/unseen_fewshot.png)

