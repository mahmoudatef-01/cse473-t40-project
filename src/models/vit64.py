"""ViT-Small-64: a small Vision Transformer for 64x64 images, trained from random initialisation.

"Small" here is relative to this project (~2.7M params); it is much smaller than the original
ViT-S (dim 384, ~22M). 8x8 patches -> 8x8 = 64 tokens + a CLS token.

  [B,3,64,64] -> norm -> Conv2d(3,192,k=8,s=8) -> 64 tokens of dim 192
  prepend CLS (65 tokens), add learned position embeddings, dropout
  6 pre-norm blocks: x += DropPath(MHSA(LN(x)));  x += DropPath(MLP(LN(x)))   (3 heads of 64, MLP 192-768-192, GELU)
  LN -> CLS token -> Linear(192, 10)
DropPath rate grows linearly from 0 (first block) to `drop_path` (last block); the 5% warm-up of the
shared learning-rate schedule is part of the common protocol.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.common import Classifier64, DropPath


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, attn_drop: float, proj_drop: float):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.attn_drop = heads, attn_drop
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        return self.proj_drop(self.proj(out.transpose(1, 2).reshape(B, N, C)))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, drop, attn_drop, drop_path):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads, attn_drop, drop)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, dim), nn.Dropout(drop))
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class ViTSmall64(Classifier64):
    def __init__(self, patch: int = 8, dim: int = 192, depth: int = 6, heads: int = 3, mlp_ratio: float = 4.0,
                 drop: float = 0.0, attn_drop: float = 0.0, drop_path: float = 0.1, num_classes: int = 10,
                 mean=(0, 0, 0), std=(1, 1, 1)):
        super().__init__(mean, std)
        n_tokens = (64 // patch) ** 2
        self.patch_embed = nn.Conv2d(3, dim, patch, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens + 1, dim))
        self.pos_drop = nn.Dropout(drop)
        dpr = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.Sequential(*[Block(dim, heads, mlp_ratio, drop, attn_drop, dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(self.input_norm(x)).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        x = self.norm(self.blocks(self.pos_drop(x)))
        return self.head(x[:, 0])


def build(patch: int = 8, dim: int = 192, depth: int = 6, heads: int = 3, mlp_ratio: float = 4.0, drop: float = 0.0,
          attn_drop: float = 0.0, drop_path: float = 0.1, num_classes: int = 10, mean=(0, 0, 0), std=(1, 1, 1),
          load_init: bool = True) -> ViTSmall64:
    return ViTSmall64(patch, dim, depth, heads, mlp_ratio, drop, attn_drop, drop_path, num_classes, mean, std)
