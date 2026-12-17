# Model A, step 2: fine-tuning

Full fine-tuning, same recipe for every backbone (see `scripts/train_model_a.py`). Model selection = best epoch by val mAP. **Val only; test untouched.**

## LR sweep (seed 0, BCE): val mAP

| backbone             |   3e-05 |   0.0001 |   0.0003 |   0.001 |
|:---------------------|--------:|---------:|---------:|--------:|
| convnext_tiny_dinov3 |   0.72  |    0.794 |    0.77  |   0.715 |
| convnext_tiny_in22k  |   0.545 |    0.719 |    0.787 |   0.786 |
| dinov2_vits14        |   0.662 |    0.735 |    0.729 |   0.653 |

## Best LR, all seeds (BCE)

Mean over seeds (sd = between-seed standard deviation). F1 columns at threshold 0.5 unless noted; `f1_micro_best_thr` uses one threshold tuned on val (slightly optimistic).

| backbone             |     lr |   seeds |   map_mean |   map_sd |   f1_micro |   f1_macro |   f1_micro_best_thr |   best_epoch |   minutes |   probe_map |   gain_vs_probe |
|:---------------------|-------:|--------:|-----------:|---------:|-----------:|-----------:|--------------------:|-------------:|----------:|------------:|----------------:|
| convnext_tiny_dinov3 | 0.0001 |       3 |     0.7834 |   0.0093 |     0.7287 |     0.6739 |              0.7427 |      26.3333 |    8.9052 |       0.637 |          0.1464 |
| convnext_tiny_in22k  | 0.0003 |       3 |     0.7828 |   0.0035 |     0.7393 |     0.6907 |              0.7466 |      23.6667 |    9.3537 |       0.651 |          0.1318 |
| dinov2_vits14        | 0.0001 |       3 |     0.7333 |   0.0045 |     0.7088 |     0.6282 |              0.7159 |      25.6667 |    9.3044 |       0.66  |          0.0733 |

## Is the winner really better?

Two sources of noise: which val plates we happened to get (bootstrap over plates, on probabilities averaged over seeds) and training randomness (sd across seeds).

| comparison                                 |   mAP diff (seed-avg probs) | 95% CI (plates)   |   seed-to-seed sd of winner |
|:-------------------------------------------|----------------------------:|:------------------|----------------------------:|
| convnext_tiny_dinov3 - convnext_tiny_in22k |                     -0.0008 | [-0.018, 0.016]   |                      0.0093 |
| convnext_tiny_dinov3 - dinov2_vits14       |                      0.036  | [0.010, 0.062]    |                      0.0093 |

## Loss ablation

|                                         |   ('val_map', 'mean') |   ('val_map', 'std') |   ('f1_micro@0.5', 'mean') |   ('f1_micro@0.5', 'std') |   ('f1_macro@0.5', 'mean') |   ('f1_macro@0.5', 'std') |
|:----------------------------------------|----------------------:|---------------------:|---------------------------:|--------------------------:|---------------------------:|--------------------------:|
| ('convnext_tiny_dinov3', 'asl', 0.0001) |                0.7504 |               0.0058 |                     0.6724 |                     0.017 |                     0.6298 |                    0.0265 |

![curves](figures/finetune_curves.png)

## All runs

| run                                  | backbone             |     lr |   seed | loss   |   val_map |   f1_micro@0.5 |   f1_macro@0.5 |   f1_micro@best_thr |   best_epoch |   last_epoch_map |   minutes |
|:-------------------------------------|:---------------------|-------:|-------:|:-------|----------:|---------------:|---------------:|--------------------:|-------------:|-----------------:|----------:|
| convnext_tiny_dinov3_lr0.0001_s0_asl | convnext_tiny_dinov3 | 0.0001 |      0 | asl    |    0.7569 |         0.6919 |         0.6604 |              0.7276 |           23 |           0.7547 |    8.9098 |
| convnext_tiny_dinov3_lr0.0001_s1_asl | convnext_tiny_dinov3 | 0.0001 |      1 | asl    |    0.748  |         0.6602 |         0.6152 |              0.7319 |           25 |           0.7469 |    8.9509 |
| convnext_tiny_dinov3_lr0.0001_s2_asl | convnext_tiny_dinov3 | 0.0001 |      2 | asl    |    0.7461 |         0.6651 |         0.6138 |              0.7345 |           25 |           0.7428 |    9.1379 |
| convnext_tiny_dinov3_lr3e-05_s0_bce  | convnext_tiny_dinov3 | 0      |      0 | bce    |    0.7202 |         0.665  |         0.5539 |              0.6986 |           29 |           0.7193 |    9.5882 |
| convnext_tiny_dinov3_lr0.0001_s0_bce | convnext_tiny_dinov3 | 0.0001 |      0 | bce    |    0.794  |         0.7257 |         0.6775 |              0.7491 |           24 |           0.7851 |    8.895  |
| convnext_tiny_dinov3_lr0.0001_s1_bce | convnext_tiny_dinov3 | 0.0001 |      1 | bce    |    0.7795 |         0.7344 |         0.6796 |              0.739  |           26 |           0.7781 |    8.8864 |
| convnext_tiny_dinov3_lr0.0001_s2_bce | convnext_tiny_dinov3 | 0.0001 |      2 | bce    |    0.7766 |         0.7259 |         0.6645 |              0.74   |           29 |           0.7766 |    8.9342 |
| convnext_tiny_dinov3_lr0.0003_s0_bce | convnext_tiny_dinov3 | 0.0003 |      0 | bce    |    0.7699 |         0.7305 |         0.6706 |              0.7458 |           28 |           0.7693 |    8.8015 |
| convnext_tiny_dinov3_lr0.001_s0_bce  | convnext_tiny_dinov3 | 0.001  |      0 | bce    |    0.7147 |         0.6933 |         0.6288 |              0.6973 |           30 |           0.7147 |   10.1068 |
| convnext_tiny_in22k_lr3e-05_s0_bce   | convnext_tiny_in22k  | 0      |      0 | bce    |    0.5455 |         0.5071 |         0.3252 |              0.5748 |           28 |           0.5452 |    9.7488 |
| convnext_tiny_in22k_lr0.0001_s0_bce  | convnext_tiny_in22k  | 0.0001 |      0 | bce    |    0.7192 |         0.6825 |         0.6332 |              0.6953 |           30 |           0.7192 |   10.0861 |
| convnext_tiny_in22k_lr0.0003_s0_bce  | convnext_tiny_in22k  | 0.0003 |      0 | bce    |    0.7866 |         0.7448 |         0.6961 |              0.7477 |           22 |           0.7848 |    9.7269 |
| convnext_tiny_in22k_lr0.0003_s1_bce  | convnext_tiny_in22k  | 0.0003 |      1 | bce    |    0.7797 |         0.7359 |         0.6889 |              0.7455 |           24 |           0.7784 |    9.391  |
| convnext_tiny_in22k_lr0.0003_s2_bce  | convnext_tiny_in22k  | 0.0003 |      2 | bce    |    0.7821 |         0.7371 |         0.687  |              0.7467 |           25 |           0.7802 |    8.9432 |
| convnext_tiny_in22k_lr0.001_s0_bce   | convnext_tiny_in22k  | 0.001  |      0 | bce    |    0.7864 |         0.7479 |         0.6961 |              0.753  |           20 |           0.7844 |    9.0587 |
| dinov2_vits14_lr3e-05_s0_bce         | dinov2_vits14        | 0      |      0 | bce    |    0.662  |         0.6347 |         0.5439 |              0.6576 |           24 |           0.6615 |    9.2438 |
| dinov2_vits14_lr0.0001_s0_bce        | dinov2_vits14        | 0.0001 |      0 | bce    |    0.7353 |         0.7103 |         0.6474 |              0.7145 |           26 |           0.7341 |    9.8779 |
| dinov2_vits14_lr0.0001_s1_bce        | dinov2_vits14        | 0.0001 |      1 | bce    |    0.7281 |         0.7011 |         0.6046 |              0.7128 |           27 |           0.7271 |    9.0177 |
| dinov2_vits14_lr0.0001_s2_bce        | dinov2_vits14        | 0.0001 |      2 | bce    |    0.7364 |         0.715  |         0.6326 |              0.7204 |           24 |           0.7357 |    9.0175 |
| dinov2_vits14_lr0.0003_s0_bce        | dinov2_vits14        | 0.0003 |      0 | bce    |    0.7292 |         0.7152 |         0.6351 |              0.7194 |           28 |           0.7278 |    9.942  |
| dinov2_vits14_lr0.001_s0_bce         | dinov2_vits14        | 0.001  |      0 | bce    |    0.6527 |         0.6497 |         0.5789 |              0.6551 |           30 |           0.6527 |    9.5864 |

