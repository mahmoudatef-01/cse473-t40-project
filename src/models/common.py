"""Shared pieces of the three advanced classifiers.

Every advanced classifier takes images in [0, 1] and normalises them INSIDE the model with the
TRAIN channel statistics (mean/std are buffers, so they live in every checkpoint and
src/evaluate.py applies exactly the same transform).
"""
import torch
import torch.nn as nn


class TrainStatsNorm(nn.Module):
    """(x - mean) / std with TRAIN-only channel statistics held as buffers."""

    def __init__(self, mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class DropPath(nn.Module):
    """Stochastic depth: drops the whole residual branch per sample; identity in eval mode."""

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty(x.shape[0], *([1] * (x.dim() - 1))).bernoulli_(keep)
        return x * mask / keep


NO_DECAY_NAMES = ("pos_embed", "cls_token")


def split_decay_groups(model: nn.Module):
    """Two optimiser groups: weights that get weight decay, and those that do not.

    No decay for 1-D parameters (norm scales/shifts and biases), `pos_embed` and `cls_token`.
    The same mask is used for all three advanced families and for the optimiser study (Step 2).
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or name.endswith(NO_DECAY_NAMES) else decay).append(p)
    groups = [{"params": decay, "lr_scale": 1.0}]
    if no_decay:
        groups.append({"params": no_decay, "lr_scale": 1.0, "no_decay": True})
    return groups


class Classifier64(nn.Module):
    """Base class: input normalisation (`input_norm`) + decay grouping."""

    def __init__(self, mean, std):
        super().__init__()
        self.input_norm = TrainStatsNorm(mean, std)

    def param_groups(self):
        return split_decay_groups(self)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
