# Model A, step 1: linear probe of frozen backbones

Frozen features (448x336 input) -> one logistic regression per class (95 + `other`). Same recipe for all backbones; L2 picked by val mAP. **Val only; test untouched.**

- mAP macro averages AP over classes with >= 1 positive in val (93 of 96).
- 95% CIs: estimate ± 1.96 SE, SE from a bootstrap over val *plates* (1000 resamples), not dishes. Percentile CIs are biased here: duplicated plates inflate AP.
- `F1 @best thr` uses one threshold for all classes tuned on val itself, so it is slightly optimistic.

| backbone             | timm id                          |   val mAP | 95% CI         |   train mAP |   F1 micro @0.5 |   F1 macro @0.5 | F1 micro @best thr   |   best L2 |
|:---------------------|:---------------------------------|----------:|:---------------|------------:|----------------:|----------------:|:---------------------|----------:|
| dinov2_vits14        | vit_small_patch14_dinov2.lvd142m |     0.66  | [0.618, 0.702] |       0.996 |           0.603 |           0.508 | 0.633 (thr 0.27)     |     3e-05 |
| convnext_tiny_in22k  | convnext_tiny.fb_in22k_ft_in1k   |     0.651 | [0.607, 0.695] |       1     |           0.602 |           0.513 | 0.627 (thr 0.32)     |     1e-05 |
| convnext_tiny_dinov3 | convnext_tiny.dinov3_lvd1689m    |     0.637 | [0.597, 0.677] |       0.995 |           0.591 |           0.474 | 0.623 (thr 0.33)     |     3e-05 |

## Is the winner really better?

Paired bootstrap (same plate resamples for every backbone):

| comparison                           |   mAP diff | 95% CI          |   share of resamples with diff <= 0 |
|:-------------------------------------|-----------:|:----------------|------------------------------------:|
| dinov2_vits14 - convnext_tiny_in22k  |      0.009 | [-0.019, 0.037] |                               0.363 |
| dinov2_vits14 - convnext_tiny_dinov3 |      0.023 | [-0.013, 0.059] |                               0.208 |

## Where it fails: AP by class frequency

Mean val AP of classes grouped by number of train dishes:

| n_train   |   AP dinov2_vits14 |   AP convnext_tiny_in22k |   AP convnext_tiny_dinov3 |
|:----------|-------------------:|-------------------------:|--------------------------:|
| 20-49     |              0.601 |                    0.599 |                     0.602 |
| 50-99     |              0.707 |                    0.691 |                     0.64  |
| 100-299   |              0.674 |                    0.67  |                     0.661 |
| 300+      |              0.611 |                    0.566 |                     0.644 |

![per-class AP](figures/probe_ap_vs_freq.png)

Hardest classes for `dinov2_vits14` (with >= 3 val positives):

|   class_idx | name           |   n_train |   n_val |   AP convnext_tiny_in22k |   AP convnext_tiny_dinov3 |   AP dinov2_vits14 |
|------------:|:---------------|----------:|--------:|-------------------------:|--------------------------:|-------------------:|
|          85 | soy sauce      |        24 |       3 |                    0.442 |                     0.591 |              0.105 |
|          75 | sugar          |        35 |       5 |                    0.399 |                     0.469 |              0.123 |
|          22 | chard          |       131 |      14 |                    0.219 |                     0.269 |              0.258 |
|          77 | country rice   |        31 |       7 |                    0.35  |                     0.185 |              0.268 |
|          52 | mustard greens |        72 |      25 |                    0.609 |                     0.477 |              0.337 |
|          88 | figs           |        22 |      15 |                    0.359 |                     0.235 |              0.353 |
|          23 | fish           |       129 |      31 |                    0.448 |                     0.479 |              0.381 |
|          87 | cranberries    |        22 |       3 |                    0.389 |                     0.428 |              0.389 |
|          27 | pineapple      |       124 |       8 |                    0.489 |                     0.495 |              0.395 |
|          25 | bell peppers   |       126 |      14 |                    0.586 |                     0.407 |              0.397 |

`other` AP: dinov2_vits14 0.679, convnext_tiny_in22k 0.573, convnext_tiny_dinov3 0.652

L2 sweep (val mAP): dinov2_vits14: {0.0: 0.6321, 1e-06: 0.6418, 3e-06: 0.6532, 1e-05: 0.6592, 3e-05: 0.66, 0.0001: 0.6419, 0.0003: 0.6062, 0.001: 0.5611, 0.003: 0.5085, 0.01: 0.4532}; convnext_tiny_in22k: {0.0: 0.6057, 1e-06: 0.632, 3e-06: 0.6426, 1e-05: 0.6511, 3e-05: 0.6481, 0.0001: 0.6377, 0.0003: 0.6128, 0.001: 0.5746, 0.003: 0.5116, 0.01: 0.4607}; convnext_tiny_dinov3: {0.0: 0.5924, 1e-06: 0.6117, 3e-06: 0.624, 1e-05: 0.6314, 3e-05: 0.6369, 0.0001: 0.6133, 0.0003: 0.5791, 0.001: 0.5414, 0.003: 0.5, 0.01: 0.4506}

