"""Pretrained backbones (timm) and how we pool them into one vector per image."""

from __future__ import annotations

import timm
import torch

# name -> timm id. Two ConvNeXt-Tiny variants separate "architecture" from "pretraining":
# same CNN, supervised (ImageNet-22k labels) vs self-supervised (DINOv3).
BACKBONES = {
    "convnext_tiny_in22k": "convnext_tiny.fb_in22k_ft_in1k",
    "convnext_tiny_dinov3": "convnext_tiny.dinov3_lvd1689m",
    "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
}


def is_vit(model: torch.nn.Module) -> bool:
    return hasattr(model, "num_prefix_tokens")


def create(name: str, pretrained: bool = True, **kwargs) -> torch.nn.Module:
    """kwargs go to timm (e.g. drop_path_rate)."""
    timm_id = BACKBONES[name]
    if "vit" in timm_id:
        kwargs["dynamic_img_size"] = True  # ViT at 448x336, not 518x518
    return timm.create_model(timm_id, pretrained=pretrained, num_classes=0, **kwargs)


def norm_stats(model: torch.nn.Module) -> tuple[tuple, tuple]:
    cfg = timm.data.resolve_model_data_config(model)
    return cfg["mean"], cfg["std"]


def pooled(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """One vector per image.

    ConvNeXt: global average pool (+ its final norm), 768-d.
    ViT (DINOv2 protocol): [CLS token, mean of patch tokens] concatenated, 2 x 384 = 768-d.
    """
    f = model.forward_features(x)
    if is_vit(model):
        return torch.cat([f[:, 0], f[:, model.num_prefix_tokens:].mean(1)], dim=1)
    return model.forward_head(f, pre_logits=True)
