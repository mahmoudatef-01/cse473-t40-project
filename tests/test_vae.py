import numpy as np
import torch
from src.vae import ConvVAE, count_active_units, seed_everything, vae_loss_function


def test_conv_vae_shapes_and_kl():
    seed_everything(42)
    model = ConvVAE(latent_dim=64)
    x = torch.rand(8, 3, 64, 64)

    # 1. Training forward pass shapes & non-negative KL
    model.train()
    recon_x, mu, logvar = model(x)
    assert recon_x.shape == (8, 3, 64, 64)
    assert mu.shape == (8, 64)
    assert logvar.shape == (8, 64)
    assert torch.all(recon_x >= 0.0) and torch.all(recon_x <= 1.0)

    total_loss, recon_mse, kl = vae_loss_function(recon_x, x, mu, logvar, beta=1.0, loss_type="mse")
    assert total_loss.item() > 0.0
    assert recon_mse.item() >= 0.0
    assert kl.item() >= 0.0

    # 2. Deterministic eval pass
    model.eval()
    with torch.no_grad():
        r1, _, _ = model(x)
        r2, _, _ = model(x)
    assert torch.allclose(r1, r2), "Eval mode output must be deterministic"

    # 3. Active units diagnostic
    collapsed = np.zeros((20, 64), dtype=np.float32)
    active = np.random.default_rng(42).normal(0, 1.0, size=(20, 64)).astype(np.float32)
    assert count_active_units(collapsed) == 0
    assert count_active_units(active) == 64


if __name__ == "__main__":
    test_conv_vae_shapes_and_kl()
    print("ALL VAE UNIT TESTS PASSED!")