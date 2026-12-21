"""Pure linear probe, nn.Linear(128, 10), on the frozen M1 VAE encoder's latent mean mu(x).

Why mu and not a sampled z: mu is the deterministic posterior mean; sampling adds noise that the
probe would have to average out, and makes evaluation non-deterministic.

Training uses codes cached once from un-augmented images (no augmentation, as in the M1 protocol):
  build_mu_cache -> mu_vae_run3.npz with TRAIN/VAL/TEST codes + labels + TRAIN-only mu_mean/mu_std.
Standardisation uses TRAIN-only statistics (all 11,700 TRAIN images; no labels are used for them, so
the same statistics serve the 10% label budget). They live as buffers inside the model, hence inside
every checkpoint, and src/evaluate.py applies exactly the same transform.

The model accepts either 4-D images (encode -> standardise -> linear) or 2-D codes (standardise ->
linear). The saved checkpoint contains the frozen encoder, so it can be evaluated on raw images.
"""
import hashlib

import numpy as np
import torch
import torch.nn as nn

from src.vae import ConvVAE


class LinearProbe(nn.Module):
    def __init__(self, latent_dim: int = 128, num_classes: int = 10):
        super().__init__()
        vae = ConvVAE(latent_dim=latent_dim)
        self.encoder_conv = vae.encoder_conv
        self.fc_mu = vae.fc_mu
        for p in list(self.encoder_conv.parameters()) + list(self.fc_mu.parameters()):
            p.requires_grad = False
        self.register_buffer("mu_mean", torch.zeros(latent_dim))
        self.register_buffer("mu_std", torch.ones(latent_dim))
        self.fc = nn.Linear(latent_dim, num_classes)

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder_conv.eval()  # frozen: keep BatchNorm running statistics fixed
        self.fc_mu.eval()
        return self

    def set_standardisation(self, mean, std):
        self.mu_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.mu_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def load_vae_encoder(self, ckpt_path: str):
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
        self.encoder_conv.load_state_dict({k[len("encoder_conv."):]: v for k, v in state.items() if k.startswith("encoder_conv.")})
        self.fc_mu.load_state_dict({k[len("fc_mu."):]: v for k, v in state.items() if k.startswith("fc_mu.")})

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_mu(self.encoder_conv(x).flatten(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        codes = self.encode(x).float() if x.dim() == 4 else x.float()
        return self.fc((codes - self.mu_mean) / self.mu_std)


def build(latent_dim: int = 128, num_classes: int = 10, init_ckpt: str = None, load_init: bool = True) -> LinearProbe:
    model = LinearProbe(latent_dim, num_classes)
    if load_init:
        if init_ckpt is None:
            raise ValueError("linear_probe needs init_ckpt (the M1 VAE checkpoint)")
        model.load_vae_encoder(init_ckpt)
    return model


# ------------------------------------------------------------------------------- code cache
def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def encode_uint8(probe: LinearProbe, x_uint8: np.ndarray, device="cpu", batch_size: int = 500) -> np.ndarray:
    """mu(x) for NHWC uint8 images; eval mode, fp32, no augmentation."""
    probe = probe.to(device).eval()
    out = []
    for i in range(0, len(x_uint8), batch_size):
        xb = torch.from_numpy(x_uint8[i:i + batch_size]).permute(0, 3, 1, 2).float().div(255.0).to(device)
        out.append(probe.encode(xb).float().cpu().numpy())
    return np.concatenate(out, axis=0)


def build_mu_cache(npz_path: str, vae_ckpt: str, out_path: str, device="cpu", latent_dim: int = 128) -> dict:
    """Encode TRAIN/VAL/TEST once (un-augmented) and save codes + TRAIN-only mu_mean/mu_std."""
    data = np.load(npz_path)
    probe = LinearProbe(latent_dim)
    probe.load_vae_encoder(vae_ckpt)
    cache = {}
    for split in ("train", "val", "test"):
        cache[f"mu_{split}"] = encode_uint8(probe, data[f"X_{split}"], device)
        cache[f"y_{split}"] = data[f"y_{split}"].astype(np.int64)
    cache["mu_mean"] = cache["mu_train"].mean(0).astype(np.float32)
    cache["mu_std"] = (cache["mu_train"].std(0) + 1e-6).astype(np.float32)  # TRAIN only
    cache["vae_ckpt_sha256"] = np.array(_sha256(vae_ckpt))
    np.savez(out_path, **cache)
    return cache


def load_mu_cache(path: str) -> dict:
    d = np.load(path)
    return {k: d[k] for k in d.files}


def verify_mu_cache(cache: dict, npz_path: str, vae_ckpt: str, device="cpu", n_check: int = 64, latent_dim: int = 128):
    """Cleanliness checks: shapes/labels match the dataset, all finite, TRAIN-only stats, and
    re-encoding raw (un-augmented) images reproduces the cached codes."""
    data = np.load(npz_path)
    for split in ("train", "val", "test"):
        mu, y = cache[f"mu_{split}"], cache[f"y_{split}"]
        assert mu.shape == (len(data[f"X_{split}"]), latent_dim), f"{split}: bad code shape {mu.shape}"
        assert np.array_equal(y, data[f"y_{split}"]), f"{split}: labels differ from dataset"
        assert np.isfinite(mu).all(), f"{split}: non-finite codes"
    assert np.allclose(cache["mu_mean"], cache["mu_train"].mean(0), atol=1e-5), "mu_mean is not TRAIN-only"
    assert np.allclose(cache["mu_std"], cache["mu_train"].std(0) + 1e-6, atol=1e-5), "mu_std is not TRAIN-only"
    assert str(cache["vae_ckpt_sha256"]) == _sha256(vae_ckpt), "cache was built from a different VAE checkpoint"
    probe = LinearProbe(latent_dim)
    probe.load_vae_encoder(vae_ckpt)
    for split in ("train", "val", "test"):
        again = encode_uint8(probe, data[f"X_{split}"][:n_check], device)
        assert np.allclose(again, cache[f"mu_{split}"][:n_check], atol=1e-3), f"{split}: cache != raw re-encoding"
    return True
