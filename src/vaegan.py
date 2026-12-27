"""Pure PyTorch VAE-GAN (Larsen et al., 2016 style) for CSE473 Team T40 Milestone 2.

Strict constraint: NO pretrained VGG, LPIPS, or external perceptual loss networks.
All feature-matching losses use the trainable Discriminator's own intermediate feature maps.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlockDown(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, norm: str = "bn") -> None:
        super().__init__()
        def make_norm(c: int) -> nn.Module:
            if norm == "bn":
                return nn.BatchNorm2d(c)
            if norm == "gn":
                return nn.GroupNorm(min(8, c), c)
            return nn.Identity()

        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1, bias=False)
        self.norm1 = make_norm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.norm2 = make_norm(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, stride=2, bias=False)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class ResBlockUp(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, stride=1, bias=False)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x, scale_factor=2, mode="nearest")
        h = self.act(self.bn1(self.conv1(x_up)))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x_up))


class Encoder(nn.Module):
    """64x64x3 -> (mu, logvar) in R^{latent_dim}."""

    def __init__(self, latent_dim: int = 128, base_ch: int = 64) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.stem = nn.Sequential(
            nn.Conv2d(3, base_ch, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # 64 -> 32 -> 16 -> 8 -> 4
        self.b1 = ResBlockDown(base_ch, base_ch * 2)
        self.b2 = ResBlockDown(base_ch * 2, base_ch * 4)
        self.b3 = ResBlockDown(base_ch * 4, base_ch * 4)
        self.b4 = ResBlockDown(base_ch * 4, base_ch * 8)
        feat_dim = base_ch * 8 * 4 * 4
        self.fc_mu = nn.Linear(feat_dim, latent_dim)
        self.fc_logvar = nn.Linear(feat_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)
        h = self.b4(h)
        h = h.flatten(1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(-10.0, 10.0)
        return mu, logvar


class Decoder(nn.Module):
    """z in R^{latent_dim} -> 64x64x3 in [0, 1] (sigmoid) or [-1, 1] (tanh)."""

    def __init__(
        self,
        latent_dim: int = 128,
        base_ch: int = 64,
        out_activation: str = "sigmoid",
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.base_ch = base_ch
        self.out_activation = out_activation
        self.fc = nn.Linear(latent_dim, base_ch * 8 * 4 * 4)
        # 4 -> 8 -> 16 -> 32 -> 64
        self.u1 = ResBlockUp(base_ch * 8, base_ch * 4)
        self.u2 = ResBlockUp(base_ch * 4, base_ch * 4)
        self.u3 = ResBlockUp(base_ch * 4, base_ch * 2)
        self.u4 = ResBlockUp(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, 3, 3, stride=1, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(z.size(0), self.base_ch * 8, 4, 4)
        h = self.u1(h)
        h = self.u2(h)
        h = self.u3(h)
        h = self.u4(h)
        out = self.head(h)
        if self.out_activation == "sigmoid":
            return torch.sigmoid(out)
        if self.out_activation == "tanh":
            return torch.tanh(out)
        return out


class Discriminator(nn.Module):
    """Spectral-normed discriminator returning (logits, intermediate_features)."""

    def __init__(self, base_ch: int = 64, use_spectral_norm: bool = True) -> None:
        super().__init__()
        def sn(m: nn.Module) -> nn.Module:
            return nn.utils.spectral_norm(m) if use_spectral_norm else m

        self.layer1 = nn.Sequential(
            sn(nn.Conv2d(3, base_ch, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )  # 32x32
        self.layer2 = nn.Sequential(
            sn(nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )  # 16x16
        self.layer3 = nn.Sequential(
            sn(nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )  # 8x8
        self.layer4 = nn.Sequential(
            sn(nn.Conv2d(base_ch * 4, base_ch * 8, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )  # 4x4
        self.head = sn(nn.Conv2d(base_ch * 8, 1, 4, stride=1, padding=0))

    def forward(
        self, x: torch.Tensor, return_features: bool = True
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        logits = self.head(f4).view(x.size(0))
        if return_features:
            return logits, [f1, f2, f3, f4]
        return logits, []


class VAEGAN(nn.Module):
    """Unified VAE-GAN container with reparameterization and sampling helpers."""

    def __init__(
        self,
        latent_dim: int = 128,
        base_ch: int = 64,
        out_activation: str = "sigmoid",
        use_spectral_norm: bool = True,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim=latent_dim, base_ch=base_ch)
        self.decoder = Decoder(
            latent_dim=latent_dim, base_ch=base_ch, out_activation=out_activation
        )
        self.discriminator = Discriminator(
            base_ch=base_ch, use_spectral_norm=use_spectral_norm
        )

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z)
        return x_recon, mu, logvar, z

    @torch.no_grad()
    def sample(
        self, n: int, device: torch.device | str | None = None
    ) -> torch.Tensor:
        if device is None:
            device = next(self.decoder.parameters()).device
        z = torch.randn(n, self.latent_dim, device=device)
        return self.decoder(z)


class ModelEMA:
    """Exponential Moving Average wrapper for Generator/Decoder & Encoder weights."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Mean KL(q(z|x) || N(0, I)) per sample."""
    return -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()


def feature_matching_loss(
    real_feats: List[torch.Tensor], fake_feats: List[torch.Tensor]
) -> torch.Tensor:
    """L1/MSE feature matching over Discriminator intermediate activations (no VGG)."""
    loss = real_feats[0].new_tensor(0.0)
    for rf, ff in zip(real_feats, fake_feats):
        loss = loss + F.l1_loss(ff, rf.detach())
    return loss / max(1, len(real_feats))


def compute_vaegan_losses(
    model: VAEGAN,
    x_real: torch.Tensor,
    beta_kl: float = 1e-3,
    lambda_fm: float = 10.0,
    lambda_recon: float = 1.0,
    lambda_adv: float = 1.0,
    gan_type: str = "hinge",
) -> Dict[str, torch.Tensor]:
    """Compute balanced losses for D, E, and G in a single structured pass."""
    b = x_real.size(0)
    device = x_real.device

    # Forward VAE
    x_recon, mu, logvar, _ = model(x_real)
    z_prior = torch.randn(b, model.latent_dim, device=device)
    x_prior = model.decoder(z_prior)

    # Discriminator step losses (detached fakes)
    d_real_logits, _ = model.discriminator(x_real, return_features=True)
    d_recon_logits_det, _ = model.discriminator(x_recon.detach(), return_features=False)
    d_prior_logits_det, _ = model.discriminator(x_prior.detach(), return_features=False)

    if gan_type == "hinge":
        d_loss_real = F.relu(1.0 - d_real_logits).mean()
        d_loss_fake = 0.5 * (
            F.relu(1.0 + d_recon_logits_det).mean()
            + F.relu(1.0 + d_prior_logits_det).mean()
        )
        d_loss = d_loss_real + d_loss_fake
    else:  # bce
        d_loss_real = F.binary_cross_entropy_with_logits(
            d_real_logits, torch.ones_like(d_real_logits)
        )
        d_loss_fake = 0.5 * (
            F.binary_cross_entropy_with_logits(
                d_recon_logits_det, torch.zeros_like(d_recon_logits_det)
            )
            + F.binary_cross_entropy_with_logits(
                d_prior_logits_det, torch.zeros_like(d_prior_logits_det)
            )
        )
        d_loss = d_loss_real + d_loss_fake

    # Encoder & Decoder/Generator losses
    with torch.no_grad():
        _, real_feats = model.discriminator(x_real, return_features=True)
    g_recon_logits, recon_feats = model.discriminator(x_recon, return_features=True)
    g_prior_logits, _ = model.discriminator(x_prior, return_features=False)

    if gan_type == "hinge":
        g_adv = -0.5 * (g_recon_logits.mean() + g_prior_logits.mean())
    else:
        g_adv = 0.5 * (
            F.binary_cross_entropy_with_logits(
                g_recon_logits, torch.ones_like(g_recon_logits)
            )
            + F.binary_cross_entropy_with_logits(
                g_prior_logits, torch.ones_like(g_prior_logits)
            )
        )

    fm_loss = feature_matching_loss(real_feats, recon_feats)
    recon_loss = F.l1_loss(x_recon, x_real)
    kl_loss = kl_divergence(mu, logvar)

    enc_loss = beta_kl * kl_loss + lambda_fm * fm_loss + lambda_recon * recon_loss
    dec_loss = lambda_fm * fm_loss + lambda_recon * recon_loss + lambda_adv * g_adv

    return {
        "d_loss": d_loss,
        "enc_loss": enc_loss,
        "dec_loss": dec_loss,
        "kl_loss": kl_loss,
        "fm_loss": fm_loss,
        "recon_loss": recon_loss,
        "g_adv": g_adv,
        "x_recon": x_recon,
        "mu": mu,
        "logvar": logvar,
    }
