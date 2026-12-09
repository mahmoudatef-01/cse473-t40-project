import hashlib
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def seed_everything(seed: int = 42):
    """Enforces deterministic execution across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_sha256(filepath: str) -> str:
    """Computes SHA-256 checksum for a saved model checkpoint."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class ConvVAE(nn.Module):
    """
    Convolutional Variational Autoencoder for 64x64x3 RGB images.
    Encoder: 64 -> 32 -> 16 -> 8 -> 4 (256 channels -> 4096-D flat feature vector).
    Decoder: 4 -> 8 -> 16 -> 32 -> 64 (3 channels with Sigmoid output in [0, 1]).
    """

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: 4 strided convolutional blocks
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.flatten_dim = 256 * 4 * 4  # 4096
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)

        # Decoder: linear projection + 4 transposed convolutional blocks
        self.fc_decode = nn.Linear(latent_dim, self.flatten_dim)
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor):
        h = self.encoder_conv(x).flatten(start_dim=1)
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), min=-10.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_decode(z).view(-1, 256, 4, 4)
        return self.decoder_conv(h)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar


def vae_loss_function(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
    loss_type: str = "mse",
):
    """
    Computes negative ELBO = Reconstruction Loss + beta * KL Divergence.
    Uses per-image sum reduction during optimization so beta=1.0 balances
    all 12,288 pixel dimensions against d_z latent dimensions, and also
    returns per-pixel MSE for interpretable reporting in Table 1.2.
    """
    batch_size = x.size(0)
    if loss_type == "bce":
        recon_per_img = F.binary_cross_entropy(recon_x, x, reduction="sum") / batch_size
    else:
        recon_per_img = F.mse_loss(recon_x, x, reduction="sum") / batch_size

    recon_mse_pixel = F.mse_loss(recon_x, x, reduction="mean")
    kl_per_img = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp()) / batch_size
    total_loss = recon_per_img + beta * kl_per_img
    return total_loss, recon_mse_pixel, kl_per_img


def count_active_units(mu_array: np.ndarray, threshold: float = 0.01) -> int:
    """
    Counts active latent dimensions where Cov_x(E_{q(z|x)}[z_u]) > threshold
    (standard posterior collapse diagnostic).
    """
    if mu_array.shape[0] < 2:
        return 0
    variances = np.var(mu_array, axis=0, ddof=1)
    return int(np.sum(variances > threshold))