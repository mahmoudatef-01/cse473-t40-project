"""Unit tests for CSE473 Step 5 VAE-GAN (6/6 tests)."""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vaegan import (
    ModelEMA,
    VAEGAN,
    compute_vaegan_losses,
    feature_matching_loss,
    kl_divergence,
)


def _collect_forbidden_ast_hits(py_path: Path, forbidden_tokens: set[str]) -> list[str]:
    """Inspect real Python AST imports/calls/names (ignoring docstrings & comments)."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name_l = alias.name.lower()
                for tok in forbidden_tokens:
                    if tok in name_l:
                        hits.append(f"import {alias.name} (line {node.lineno})")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            for tok in forbidden_tokens:
                if tok in mod:
                    hits.append(f"from {node.module} import ... (line {node.lineno})")
            for alias in node.names:
                name_l = alias.name.lower()
                for tok in forbidden_tokens:
                    if tok in name_l:
                        hits.append(f"from {node.module} import {alias.name} (line {node.lineno})")
        elif isinstance(node, ast.Name):
            id_l = node.id.lower()
            for tok in forbidden_tokens:
                if tok in id_l:
                    hits.append(f"name {node.id} (line {node.lineno})")
        elif isinstance(node, ast.Attribute):
            attr_l = node.attr.lower()
            for tok in forbidden_tokens:
                if tok in attr_l:
                    hits.append(f"attr .{node.attr} (line {node.lineno})")
    return hits


def test_no_vgg_or_perceptual_loss() -> None:
    """1. AST/import audit: zero VGG, LPIPS, or external perceptual loss in src/vaegan.py."""
    vaegan_py = ROOT / "src" / "vaegan.py"
    assert vaegan_py.exists(), f"Missing {vaegan_py}"
    forbidden = {"vgg", "lpips", "perceptual", "torchvision"}
    hits = _collect_forbidden_ast_hits(vaegan_py, forbidden)
    assert not hits, f"Forbidden perceptual/VGG AST references found: {hits}"


def test_vaegan_forward_shapes() -> None:
    """2. Verify Encoder, Decoder, and Discriminator tensor shapes for 64x64 RGB."""
    model = VAEGAN(latent_dim=128, base_ch=16)
    x = torch.rand(4, 3, 64, 64)
    x_recon, mu, logvar, z = model(x)
    assert x_recon.shape == (4, 3, 64, 64)
    assert mu.shape == (4, 128)
    assert logvar.shape == (4, 128)
    assert z.shape == (4, 128)
    logits, feats = model.discriminator(x_recon, return_features=True)
    assert logits.shape == (4,)
    assert len(feats) == 4


def test_loss_scale_balance() -> None:
    """3. Ensure all VAE-GAN loss terms are finite, non-NaN, and reasonably scaled."""
    torch.manual_seed(42)
    model = VAEGAN(latent_dim=64, base_ch=16)
    x = torch.rand(4, 3, 64, 64)
    losses = compute_vaegan_losses(
        model,
        x,
        beta_kl=1e-3,
        lambda_fm=10.0,
        lambda_recon=1.0,
        lambda_adv=1.0,
        gan_type="hinge",
    )
    for k in ("d_loss", "enc_loss", "dec_loss", "kl_loss", "fm_loss", "recon_loss", "g_adv"):
        val = losses[k]
        assert torch.isfinite(val), f"{k} is not finite: {val}"
    assert 0.0 < float(losses["d_loss"]) < 10.0
    assert 0.0 < float(losses["recon_loss"]) < 2.0
    assert 0.0 <= float(losses["fm_loss"]) < 10.0


def test_encoder_decoder_gradients() -> None:
    """4. Verify non-zero finite gradients flow through both Encoder and Decoder."""
    torch.manual_seed(42)
    model = VAEGAN(latent_dim=64, base_ch=16)
    x = torch.rand(4, 3, 64, 64)
    losses = compute_vaegan_losses(model, x, beta_kl=1e-3, lambda_fm=10.0)
    total_eg = losses["enc_loss"] + losses["dec_loss"]
    total_eg.backward()

    enc_grad_norm = sum(
        p.grad.norm().item() for p in model.encoder.parameters() if p.grad is not None
    )
    dec_grad_norm = sum(
        p.grad.norm().item() for p in model.decoder.parameters() if p.grad is not None
    )
    assert enc_grad_norm > 0.0 and torch.isfinite(torch.tensor(enc_grad_norm))
    assert dec_grad_norm > 0.0 and torch.isfinite(torch.tensor(dec_grad_norm))


def test_ema_update() -> None:
    """5. Verify ModelEMA tracks weight updates with specified decay."""
    model = VAEGAN(latent_dim=32, base_ch=16)
    ema = ModelEMA(model.decoder, decay=0.5)
    with torch.no_grad():
        for p in model.decoder.parameters():
            p.add_(1.0)
    ema.update(model.decoder)
    p_orig = next(model.decoder.parameters())
    p_ema = next(ema.shadow.parameters())
    assert not torch.allclose(p_orig, p_ema)
    assert torch.isfinite(p_ema).all()


def test_sampling_output_range() -> None:
    """6. Verify prior sampling produces valid [0, 1] images with sigmoid activation."""
    model = VAEGAN(latent_dim=64, base_ch=16, out_activation="sigmoid")
    samples = model.sample(n=6)
    assert samples.shape == (6, 3, 64, 64)
    assert float(samples.min()) >= 0.0
    assert float(samples.max()) <= 1.0
