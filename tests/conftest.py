import numpy as np
import pytest
import torch

from src.trainer import TrainConfig
from src.vae import ConvVAE


@pytest.fixture(scope="session")
def fake_npz(tmp_path_factory):
    """Tiny stand-in for t40_dataset.npz: 10 classes, class-tinted noise images."""
    rng = np.random.default_rng(0)

    def make(n_per_class):
        xs, ys = [], []
        for c in range(10):
            base = rng.integers(0, 255, size=(1, 1, 3))
            img = np.clip(base + rng.normal(0, 40, size=(n_per_class, 64, 64, 3)), 0, 255).astype(np.uint8)
            xs.append(img)
            ys.append(np.full(n_per_class, c))
        return np.concatenate(xs), np.concatenate(ys).astype(np.int64)

    X_tr, y_tr = make(20)
    X_va, y_va = make(10)
    X_te, y_te = make(5)
    idx10 = np.concatenate([np.where(y_tr == c)[0][:2] for c in range(10)]).astype(np.int64)
    path = tmp_path_factory.mktemp("data") / "fake_t40.npz"
    np.savez(
        path, X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va, X_test=X_te, y_test=y_te,
        train_10pct_idx=idx10, train_mean=X_tr.mean((0, 1, 2)) / 255, train_std=X_tr.std((0, 1, 2)) / 255,
    )
    return str(path)


@pytest.fixture(scope="session")
def fake_vae_ckpt(tmp_path_factory):
    """Random-weight ConvVAE(128) saved in the M1 checkpoint format."""
    torch.manual_seed(0)
    vae = ConvVAE(latent_dim=128)
    path = tmp_path_factory.mktemp("vae") / "vae_fake_best.pt"
    torch.save({"model_state_dict": vae.state_dict(), "config": {"run_id": "vae_fake", "latent_dim": 128}, "epoch": 1}, path)
    return str(path)


@pytest.fixture()
def tiny_cfg():
    return TrainConfig(max_steps=40, batch_size=16, eval_every=10, patience=100, amp=False, ckpt_every_evals=1)
