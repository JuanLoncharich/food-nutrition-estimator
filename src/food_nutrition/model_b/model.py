"""Model B network: ingredient queries cross-attend over image (+ depth) tokens -> grams."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

GRAM_SCALE = 50.0  # softplus(x) * 50: the head starts near tens of grams, the typical portion


class DepthEncoder(nn.Module):
    """(2, 168, 224) depth + valid-mask -> d_model channels on the image-token grid."""

    def __init__(self, d_model: int, grid_hw: tuple[int, int]):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, d_model, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(grid_hw),
        )

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return self.net(d).flatten(2).transpose(1, 2)  # (B, H*W, d_model)


class PortionModel(nn.Module):
    """
    memory  = projected Model A tokens (+ depth tokens), with learned 2D positions
    queries = one learned embedding per class (+ HIDDEN), padded slots masked
    decoder = n_layers x [self-attention among queries, cross-attention to memory, MLP]
    head    = grams per query (softplus, so never negative)

    depth_fusion: None (no depth), "sum" (depth added to the aligned image tokens) or
    "concat" (depth tokens appended as extra memory, with a type embedding).

    query_text: optional (n_names, text_dim) fixed text embeddings. Then query i < n_names is
    asked for by its *name* (a learned projection of its embedding, so unseen foods can be
    asked about too) and index n_names is HIDDEN (a learned vector); n_query_types is ignored.
    """

    def __init__(self, n_query_types: int, img_dim: int, grid_hw: tuple[int, int], d_model: int = 256,
                 n_layers: int = 3, n_heads: int = 8, ff_mult: int = 4, dropout: float = 0.1,
                 depth_fusion: str | None = "sum", query_text: torch.Tensor | None = None):
        super().__init__()
        n_tok = grid_hw[0] * grid_hw[1]
        self.img_proj = nn.Sequential(nn.LayerNorm(img_dim), nn.Linear(img_dim, d_model))
        self.pos = nn.Parameter(torch.randn(1, n_tok, d_model) * 0.02)
        self.depth_fusion = depth_fusion
        if depth_fusion:
            self.depth_enc = DepthEncoder(d_model, grid_hw)
            self.type_emb = nn.Parameter(torch.zeros(2, d_model))
        if query_text is None:
            self.query_text = None
            self.query_emb = nn.Embedding(n_query_types, d_model)
        else:
            self.register_buffer("query_text", query_text.float())
            self.query_proj = nn.Sequential(nn.LayerNorm(query_text.shape[1]), nn.Linear(query_text.shape[1], d_model))
            self.hidden_query = nn.Parameter(torch.randn(d_model) * 0.02)
        layer = nn.TransformerDecoderLayer(d_model, n_heads, d_model * ff_mult, dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.decoder = nn.TransformerDecoder(layer, n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
                                  nn.Linear(d_model, 1))

    def forward(self, tokens: torch.Tensor, depth: torch.Tensor, q_idx: torch.Tensor) -> torch.Tensor:
        mem = self.img_proj(tokens) + self.pos
        if self.depth_fusion == "sum":
            mem = mem + self.depth_enc(depth)
        elif self.depth_fusion == "concat":
            mem = torch.cat([mem + self.type_emb[0], self.depth_enc(depth) + self.pos + self.type_emb[1]], dim=1)
        pad = q_idx < 0
        h = self.decoder(self.embed_queries(q_idx.clamp(min=0)), mem, tgt_key_padding_mask=pad)
        grams = F.softplus(self.head(h).squeeze(-1)) * GRAM_SCALE
        return grams.masked_fill(pad, 0.0)

    def embed_queries(self, q: torch.Tensor) -> torch.Tensor:
        if self.query_text is None:
            return self.query_emb(q)
        n = self.query_text.shape[0]
        e = self.query_proj(self.query_text[q.clamp(max=n - 1)])
        return torch.where((q == n)[..., None], self.hidden_query.to(e.dtype).expand_as(e), e)
