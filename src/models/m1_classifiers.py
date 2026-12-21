"""Milestone 1 classifier definitions, wrapped (NOT modified) for the M2 trainer.

The architecture is exactly src.classifier.DownstreamClassifier (ConvVAE encoder + MLP head with
dropout 0.3); src/classifier.py and src/vae.py are untouched. Only the training protocol changes.

  regime="finetune": encoder initialised from the M1 VAE checkpoint, trained end to end.
                     Encoder lr = 0.3 x base lr (M1: 3e-4 vs 1e-3), head lr = base lr.
  regime="scratch" : same architecture, random init, one lr for everything.

Input: images in [0, 1] (what the VAE saw), no extra normalisation.
"""
import torch
import torch.nn as nn

from src.classifier import DownstreamClassifier


class M1Classifier(nn.Module):
    def __init__(self, regime: str, latent_dim: int = 128):
        super().__init__()
        if regime not in ("finetune", "scratch"):
            raise ValueError("regime must be 'finetune' or 'scratch' (the frozen probe is models/linear_probe.py)")
        self.regime = regime
        self.net = DownstreamClassifier(latent_dim=latent_dim, num_classes=10, freeze_encoder=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def param_groups(self):
        enc = list(self.net.encoder_conv.parameters()) + list(self.net.fc_mu.parameters())
        head = list(self.net.head.parameters())
        return [
            {"params": enc, "lr_scale": 0.3 if self.regime == "finetune" else 1.0},
            {"params": head, "lr_scale": 1.0},
        ]


def build(regime: str, latent_dim: int = 128, init_ckpt: str = None, load_init: bool = True) -> M1Classifier:
    model = M1Classifier(regime, latent_dim)
    if regime == "finetune" and load_init:
        if init_ckpt is None:
            raise ValueError("finetune needs init_ckpt (the M1 VAE checkpoint)")
        model.net.load_pretrained_encoder(init_ckpt, torch.device("cpu"))
    return model
