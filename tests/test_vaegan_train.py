"""Step 4 trainer: loss routing, schedule, resume, records and selection rules (tiny data, CPU)."""
import json
import os
from dataclasses import replace

import pytest
import torch

from src.data import load_t40
from src.evaluate import evaluate_checkpoint
from src.vaegan import Discriminator
from src.vaegan_train import (VAEGANConfig, decode_pair, discriminator_loss, failure_signs, generator_loss,
                              load_vae, load_vaegan_config, pixel_diversity, ramp, selection_key, train_vaegan,
                              vaegan_runs)

CFG = VAEGANConfig(lambda_adv=10.0, lambda_fm=100.0, lr_d=4e-4, spectral_norm=True, real_label=0.9, ramp_frac=0.5,
                   max_steps=8, batch_size=16, log_every=2, fid_every=4, ckpt_every=2, n_fid_train=32, max_recon_mse=1.0)


@pytest.fixture(scope="module")
def data(fake_npz):
    return load_t40(fake_npz)


def run(data, ckpt, tmp, rid="m2_vaegan_t", cfg=CFG, fid=lambda x: 100.0, **kw):
    return train_vaegan(rid, cfg, data, ckpt, ckpt_dir=str(tmp / "ck"), runs_dir=str(tmp / "runs"), fid_fn=fid,
                        member="tester", fig_dir=str(tmp / "fig"), device="cpu", **kw)


def test_planned_runs_are_one_naive_and_three_stabilised():
    runs = vaegan_runs(load_vaegan_config())
    assert len(runs) == 4
    naive = runs.pop("m2_vaegan_naive")
    assert not naive.spectral_norm and naive.lambda_fm == 0 and naive.ramp_frac == 0 and naive.real_label == 1.0
    assert [c.lambda_adv for c in runs.values()] == [10, 30, 100]
    assert all(c.spectral_norm and c.lambda_fm == 10 * c.lambda_adv for c in runs.values())
    assert len({(c.max_steps, c.batch_size, c.lr_vae, c.beta_kl) for c in [naive, *runs.values()]}) == 1


def test_discriminator_matches_the_slides():
    d = Discriminator(use_spectral_norm=False)
    n = sum(p.numel() for p in d.parameters() if p.dim() > 1)
    assert n == 3072 + 131072 + 524288 + 2097152 + 8192


def test_ramp():
    assert ramp(0, CFG) == 0.0 and ramp(2, CFG) == 0.5 and ramp(7, CFG) == 1.0
    assert ramp(0, replace(CFG, ramp_frac=0.0)) == 1.0


def test_each_turn_trains_only_its_own_side(data, fake_vae_ckpt):
    vae, disc = load_vae(fake_vae_ckpt, "cpu"), Discriminator()
    x = data.train_x[:8].float() / 255
    x_rec, x_prior, mu, logvar = decode_pair(vae, x)
    d_loss, _, _ = discriminator_loss(disc, x, x_rec, x_prior, 0.9)
    d_loss.backward()
    assert all(p.grad is None for p in vae.parameters()) and any(p.grad is not None for p in disc.parameters())
    disc.zero_grad(set_to_none=True)
    disc.requires_grad_(False)
    generator_loss(disc, x, x_rec, x_prior, mu, logvar, CFG, step=7)["total"].backward()
    assert all(p.grad is not None for p in vae.parameters()) and all(p.grad is None for p in disc.parameters())


def test_loss_without_gan_terms_is_the_m1_loss(data, fake_vae_ckpt):
    from src.vae import vae_loss_function
    vae = load_vae(fake_vae_ckpt, "cpu")
    x = data.train_x[:8].float() / 255
    x_rec, x_prior, mu, logvar = decode_pair(vae, x)
    g = generator_loss(Discriminator(), x, x_rec, x_prior, mu, logvar, CFG, step=0)  # ramp(0) = 0
    assert torch.allclose(g["total"], vae_loss_function(x_rec, x, mu, logvar, beta=1.0)[0], rtol=1e-5)


def test_run_record_checkpoint_and_samples(data, fake_vae_ckpt, fake_npz, tmp_path):
    fids = iter([90.0, 120.0])
    rec = run(data, fake_vae_ckpt, tmp_path, fid=lambda x: next(fids))
    assert rec["status"] == "completed" and rec["steps_run"] == 8 and rec["member"] == "tester"
    assert rec["selected_step"] == 4 and rec["fid_2048"] == 90.0            # best point, not the last one
    assert [h["step"] for h in rec["history"]] == [2, 4, 6, 8]
    assert [h["fid"] for h in rec["history"]] == [None, 90.0, None, 120.0]
    assert os.path.exists(tmp_path / "fig" / "vaegan_samples_m2_vaegan_t.png")
    best = tmp_path / "ck" / "m2_vaegan_t" / "best.pt"
    assert not os.path.exists(best.with_name("last.pt"))
    r = evaluate_checkpoint(str(best), "val", fake_npz)
    assert r["kind"] == "m2_vaegan" and r["recon_mse_per_pixel"] == pytest.approx(rec["val_recon_mse"], abs=2e-6)
    assert run(data, fake_vae_ckpt, tmp_path, fid=None)["selected_step"] == 4  # finished: not trained again


def test_resume_gives_the_same_result_as_one_session(data, fake_vae_ckpt, tmp_path):
    full = run(data, fake_vae_ckpt, tmp_path, rid="m2_vaegan_full")
    cut = run(data, fake_vae_ckpt, tmp_path, rid="m2_vaegan_cut", max_session_steps=3)
    assert cut["status"] == "running"
    resumed = run(data, fake_vae_ckpt, tmp_path, rid="m2_vaegan_cut")
    assert resumed["status"] == "completed"
    a, b = (torch.load(tmp_path / "ck" / r / "best.pt", weights_only=False)["model_state_dict"]
            for r in ("m2_vaegan_full", "m2_vaegan_cut"))
    assert all(torch.allclose(a[k].float(), b[k].float(), atol=1e-5) for k in a)
    assert [h["step"] for h in full["history"]] == [h["step"] for h in resumed["history"]]
    assert full["history"][-1]["rec"] == pytest.approx(resumed["history"][-1]["rec"], rel=1e-4)


def test_divergence_and_crash_are_recorded(data, fake_vae_ckpt, tmp_path):
    rec = run(data, fake_vae_ckpt, tmp_path, rid="m2_vaegan_nan", cfg=replace(CFG, lambda_adv=float("nan")))
    assert rec["status"] == "failed" and "non-finite" in rec["failure_notes"]

    def boom(x):
        raise RuntimeError("inception missing")
    with pytest.raises(RuntimeError):
        run(data, fake_vae_ckpt, tmp_path, rid="m2_vaegan_crash", fid=boom)
    saved = json.load(open(tmp_path / "runs" / "m2_vaegan_crash.json"))
    assert saved["status"] == "failed" and "inception missing" in saved["failure_notes"]


def test_benchmark_does_not_touch_the_real_run(data, fake_vae_ckpt, tmp_path):
    rec = run(data, fake_vae_ckpt, tmp_path, benchmark_steps=2)
    assert rec["status"] == "benchmark" and rec["projected_min_for_max_steps"] >= 0
    assert os.listdir(tmp_path / "runs") == ["bench_m2_vaegan_t.json"] and not os.path.exists(tmp_path / "ck")


def test_selection_and_failure_rules():
    assert selection_key(50, 0.05, 0.02) > selection_key(200, 0.015, 0.02)   # too blurry or unfaithful loses first
    assert selection_key(50, 0.015, 0.02) < selection_key(60, 0.010, 0.02)
    ok = [{"p_real": 0.6, "p_fake": 0.4, "diversity_ratio": 0.9}] * 8
    assert failure_signs(ok) == []
    bad = ok[:4] + [{"p_real": 0.99, "p_fake": 0.01, "diversity_ratio": 0.2}] * 4
    assert len(failure_signs(bad)) == 2
    assert pixel_diversity(torch.full((4, 3, 8, 8), 7, dtype=torch.uint8)) == 0
