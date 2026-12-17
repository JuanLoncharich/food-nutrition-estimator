"""Model A network: pretrained backbone + one linear head (one sigmoid per class)."""

from __future__ import annotations

import timm.optim
import torch
from torch import nn

from food_nutrition.model_a import backbones


class IngredientClassifier(nn.Module):
    def __init__(self, backbone: str, n_classes: int, drop_path: float = 0.1, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone
        self.backbone = backbones.create(backbone, pretrained=pretrained, drop_path_rate=drop_path)
        dim = 2 * self.backbone.num_features if backbones.is_vit(self.backbone) else self.backbone.num_features
        self.head = nn.Linear(dim, n_classes)

    def init_head_bias(self, class_prior: torch.Tensor) -> None:
        """Start from 'predict each class's frequency' instead of 0.5 for everything."""
        p = class_prior.clamp(1e-4, 1 - 1e-4)
        with torch.no_grad():
            self.head.bias.copy_(torch.log(p / (1 - p)))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return backbones.pooled(self.backbone, x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def param_groups(model: IngredientClassifier, weight_decay: float, bottom_scale: float = 0.03) -> list[dict]:
    """Layer-wise LR decay: each backbone layer gets lr * decay**(depth from the top).

    Early layers (edges, textures) barely move; the new head trains at the full LR.
    Backbones have different depths (ConvNeXt-T 20 levels, ViT-S 13), so instead of one shared
    decay factor we fix the *bottom* layer's scale and derive decay per backbone: same total
    decay, fair comparison. Each group carries an `lr_scale` that the scheduler multiplies in.
    """
    probe = timm.optim.param_groups_layer_decay(model.backbone, layer_decay=0.5)
    n_levels = len({g["lr_scale"] for g in probe})
    decay = bottom_scale ** (1 / (n_levels - 1))
    groups = timm.optim.param_groups_layer_decay(model.backbone, weight_decay=weight_decay, layer_decay=decay)
    groups.append({"params": [model.head.weight], "weight_decay": weight_decay, "lr_scale": 1.0})
    groups.append({"params": [model.head.bias], "weight_decay": 0.0, "lr_scale": 1.0})
    return groups
