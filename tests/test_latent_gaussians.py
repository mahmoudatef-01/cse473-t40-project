"""Unit tests for Step 4 latent Gaussian fitting, sampling, leakage hygiene, and copy-check."""
import json
import os
import tempfile

import numpy as np
import torch

from src.latent_gaussians import (
    compute_nearest_train,
    encode_mu,
    fit_class_gaussians,
    fit_global_gaussian,
    load_gaussian_fits,
    sample_class_balanced,
    sample_class_counts,
    sample_gaussian,
    save_gaussian_fits,
)
from src.vae import ConvVAE
from src.vae_gen_eval import (
    compute_classifier_agreement,
    compute_val_recon_mse,
    decode_latents_to_uint8,
    save_class_grid_figure,
    save_copy_check_figure,
    save_png_dir,
    save_prior_vs_fitted_figure,
    write_table_2_3,
)


def test_global_gaussian_rank_deficient_jitter_and_nan_free():
    rng = np.random.default_rng(0)
    mu = rng.normal(loc=1.5, scale=0.3, size=(10, 32))
    g = fit_global_gaussian(mu, jitter_init=1e-6, source_split="train")
    assert g["jitter"] > 0.0
    assert g["min_eig"] > 0.0
    z = sample_gaussian(g, 200, rng)
    assert z.shape == (200, 32)
    assert z.dtype == np.float32
    assert np.all(np.isfinite(z))


def test_class_gaussians_ledoit_wolf_n_less_than_d():
    rng = np.random.default_rng(42)
    mu = rng.normal(size=(10 * 117, 128))
    y = np.repeat(np.arange(10), 117)
    fits = fit_class_gaussians(mu, y, num_classes=10, method="ledoit_wolf", source_split="train_10pct")
    assert len(fits) == 10
    for c in range(10):
        assert 0.0 <= fits[c]["shrinkage"] <= 1.0
        assert fits[c]["min_eig"] > 0.0
        assert fits[c]["source_split"] == "train_10pct"
    z_bal, y_bal = sample_class_balanced(fits, per_class=5, rng=rng)
    assert z_bal.shape == (50, 128) and y_bal.shape == (50,)
    assert np.all(np.isfinite(z_bal))
    counts = {c: 29 for c in range(10)}
    z_cnt, y_cnt = sample_class_counts(fits, counts, rng=rng)
    assert z_cnt.shape == (290, 128) and y_cnt.shape == (290,)


def test_class_gaussians_diagonal_and_roundtrip_io():
    rng = np.random.default_rng(7)
    mu = rng.normal(size=(60, 16))
    y = np.repeat(np.arange(3), 20)
    gf = fit_global_gaussian(mu)
    cf = fit_class_gaussians(mu, y, num_classes=3, method="diagonal")
    with tempfile.TemporaryDirectory() as td:
        npz_p = os.path.join(td, "fits.npz")
        meta_p = os.path.join(td, "fits.json")
        save_gaussian_fits(gf, cf, npz_p, meta_p)
        gf2, cf2 = load_gaussian_fits(npz_p, meta_p)
        assert np.allclose(gf["mean"], gf2["mean"])
        assert np.allclose(gf["chol"], gf2["chol"])
        assert sorted(cf2.keys()) == [0, 1, 2]
        assert np.allclose(cf[1]["cov"], cf2[1]["cov"])


def test_compute_nearest_train_exact_and_loo():
    rng = torch.Generator().manual_seed(123)
    ref = torch.randint(0, 256, (20, 3, 8, 8), dtype=torch.uint8, generator=rng)
    idx, dist = compute_nearest_train(ref[:5], ref, device=torch.device("cpu"))
    assert np.array_equal(idx, np.arange(5))
    assert np.allclose(dist, 0.0, atol=1e-5)
    idx_loo, dist_loo = compute_nearest_train(
        ref[:5], ref, device=torch.device("cpu"), exclude_self_indices=torch.arange(5)
    )
    assert np.all(idx_loo != np.arange(5))
    assert np.all(dist_loo > 0.0)


def test_encode_decode_recon_png_and_figures():
    torch.manual_seed(0)
    vae = ConvVAE(latent_dim=16)
    x_u8 = torch.randint(0, 256, (12, 3, 64, 64), dtype=torch.uint8)
    mu = encode_mu(vae, x_u8, torch.device("cpu"), batch_size=5)
    assert mu.shape == (12, 16) and np.all(np.isfinite(mu))
    recon = compute_val_recon_mse(vae, x_u8, torch.device("cpu"), batch_size=5)
    assert 0.0 <= recon["val_recon_mse"] <= 1.0
    z = np.random.default_rng(1).normal(size=(80, 16)).astype(np.float32)
    imgs = decode_latents_to_uint8(vae, z, torch.device("cpu"), batch_size=32)
    assert imgs.shape == (80, 3, 64, 64) and imgs.dtype == torch.uint8

    ag = compute_classifier_agreement(np.repeat(np.arange(10), 8), np.repeat(np.arange(10), 8), num_classes=10)
    assert ag["agreement_pct"] == 100.0

    with tempfile.TemporaryDirectory() as td:
        pdir = os.path.join(td, "pngs")
        assert save_png_dir(imgs[:5], pdir, max_workers=2) == 5
        assert save_png_dir(imgs[:5], pdir, max_workers=2) == 5
        p1 = os.path.join(td, "prior_vs_fit.png")
        p2 = os.path.join(td, "class_grid.png")
        p3 = os.path.join(td, "copy_check.png")
        save_prior_vs_fitted_figure(imgs[:64], imgs[:64], p1, fid_prior=120.5, fid_fitted=105.2)
        save_class_grid_figure(imgs[:80], [f"c{i}" for i in range(10)], p2, per_class=8, agreement_per_class=ag["per_class_agreement_pct"])
        d_gen = np.linspace(5.0, 25.0, 40)
        d_real = np.linspace(6.0, 28.0, 40)
        save_copy_check_figure(imgs[:16], imgs[:16], d_gen[:16], d_gen, d_real, p3)
        for p in (p1, p2, p3):
            assert os.path.exists(p) and os.path.getsize(p) > 5000

        mp = os.path.join(td, "m.json")
        cp = os.path.join(td, "table_2_3.csv")
        with open(mp, "w") as f:
            json.dump({
                "primary_classifier_id": "mock",
                "val_recon": recon,
                "active_units_train": 16,
                "fid_kid": {"prior": {"fid": 120.0, "kid_mean": 0.1, "kid_std": 0.01, "n_gen": 10000, "torch_fidelity_version": "0.3.0"}},
                "classifier_agreement": {"mock": {"prior": {"normalized_entropy": 0.9}}},
                "copy_check": {"prior": {"min": 5.0, "median": 12.0}},
            }, f)
        write_table_2_3(mp, cp)
        assert os.path.exists(cp)
