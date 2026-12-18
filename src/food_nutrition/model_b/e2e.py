"""End-to-end Model B: the Model A backbone is unfrozen and also learns to measure portions.

Starts from the two trained pieces (LP-FT: first train the head on frozen features, then
fine-tune everything): the selected Model A (backbone + ingredient head) and a Model B trained on
its frozen tokens. The tokens fed to Model B are exactly the ones `prepare_model_b.py` cached
(ConvNeXt `forward_features`, 10x14 grid), so the warm start is consistent. Optionally the
ingredient head keeps training (auxiliary BCE), so recognition is not forgotten.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from food_nutrition.model_a import backbones
from food_nutrition.model_a.data import cached_images
from food_nutrition.model_a.model import IngredientClassifier
from food_nutrition.model_b.data import FLIPS, PortionTargets, depth_input
from food_nutrition.model_b.model import PortionModel


class EndToEndPortion(nn.Module):
    def __init__(self, classifier: IngredientClassifier, portion: PortionModel):
        super().__init__()
        assert not backbones.is_vit(classifier.backbone), "token layout below is ConvNeXt's"
        self.classifier, self.portion = classifier, portion

    def forward(self, x: torch.Tensor, depth: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bb = self.classifier.backbone
        f = bb.forward_features(x)  # (B, 768, 10, 14)
        logits = self.classifier.head(bb.forward_head(f, pre_logits=True))
        return self.portion(f.flatten(2).transpose(1, 2), depth, q), logits


class ImagePortionDataset(Dataset):
    """(uint8 image, depth, targets, multi-hot) per dish. In training: a random flip applied to
    image and depth alike, plus brightness/contrast jitter on the image only. Normalization to the
    backbone's mean/std happens on the GPU."""

    def __init__(self, split: str, targets: PortionTargets, Y: np.ndarray, depth: np.ndarray | None,
                 depth_norm: tuple[float, float], train: bool):
        self.images = cached_images(split)
        self.t, self.Y, self.depth, self.train = targets, Y, depth, train
        self.mu, self.sd = depth_norm
        self.jitter = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1)

    def __len__(self) -> int:
        return len(self.t.dish_ids)

    def __getitem__(self, i: int):
        v = np.random.randint(len(FLIPS)) if self.train else 0
        x = torch.from_numpy(np.array(self.images[i])).permute(2, 0, 1)  # (3, H, W) uint8
        if FLIPS[v]:
            x = torch.flip(x, FLIPS[v])
        if self.train:
            x = self.jitter(x)
        depth = depth_input(self.depth, i, FLIPS[v], self.mu, self.sd)
        return (x, depth, torch.from_numpy(self.t.q_idx[i]), torch.from_numpy(self.t.grams[i]),
                torch.from_numpy(self.t.density[i]), torch.from_numpy(self.Y[i]), i)
