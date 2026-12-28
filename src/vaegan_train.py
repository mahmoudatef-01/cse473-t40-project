"""Step 4 - train the M1 ConvVAE together with a discriminator (VAE-GAN, after Larsen et al., 2016).

The encoder and decoder are the M1 `ConvVAE`, warm-started from its checkpoint, so the comparison with
the M1 VAE isolates the adversarial training. Only the discriminator is new, trained from scratch.

    encoder + decoder:  rec + beta*KL + r(t) * (lambda_adv * adv + lambda_fm * fm)
    discriminator:      BCE(D(x), real_label) + 0.5 * [BCE(D(x_rec), 0) + BCE(D(x_prior), 0)]

rec  squared error summed over the 12,288 values of an image, mean over the batch (the M1 scaling)
KL   summed over the latent dimensions, mean over the batch
adv  BCE(D(fake), 1) over reconstructions and N(0, I) samples (non-saturating loss)
fm   L1 distance between the discriminator features of x and x_rec; no pretrained network is involved
r(t) linear ramp from 0 to 1 over the first `ramp_frac` of the steps

Images are not augmented: the M1 VAE was trained without augmentation, and the zero padding of the
classifier augmentation would teach the decoder to draw black borders.

On a GPU the networks run in fp16 with a GradScaler (3.5 times faster on a T4); every loss is computed in
float32. On a CPU everything is float32.

Checkpoints: <ckpt_dir>/<run_id>/last.pt (resume, removed when the run ends) and best.pt.
"""
import math
import os
import time
import traceback
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from src.data import StepBatcher
from src.latent_gaussians import encode_mu, fit_global_gaussian, sample_gaussian
from src.run_logger import RunRecord, get_git_hash
from src.trainer import _atomic_save, _get_rng_state, _seed_all, _set_rng_state
from src.vae import ConvVAE
from src.vae_gen_eval import _make_mosaic, _to_hwc, compute_val_recon_mse, decode_latents_to_uint8
from src.vaegan import Discriminator, feature_matching_loss, kl_divergence

FINISHED = ("completed", "diverged")


@dataclass
class VAEGANConfig:
    lambda_adv: float
    lambda_fm: float
    lr_d: float
    spectral_norm: bool
    real_label: float
    ramp_frac: float
    latent_dim: int = 128
    max_steps: int = 9100
    batch_size: int = 128
    lr_vae: float = 1e-4
    beta_kl: float = 1.0
    log_every: int = 91
    fid_every: int = 910
    ckpt_every: int = 455
    n_fid_train: int = 2048
    max_recon_mse: float = 0.0224
    amp: bool = True


def load_vaegan_config(path: str = "configs/m2/vaegan.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def vaegan_runs(cfg: dict) -> dict:
    """{run_id: VAEGANConfig} for every planned Step 4 run."""
    shared = cfg["vaegan"]["shared"]
    return {rid: VAEGANConfig(**shared, **own) for rid, own in cfg["vaegan"]["runs"].items()}


def load_vae(ckpt_path: str, device) -> ConvVAE:
    """A ConvVAE from an M1 VAE checkpoint or a Step 4 best.pt (both store config.latent_dim)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vae = ConvVAE(latent_dim=int(ck["config"]["latent_dim"]))
    vae.load_state_dict(ck["model_state_dict"])
    return vae.to(device)


def ramp(step: int, cfg: VAEGANConfig) -> float:
    n = int(round(cfg.ramp_frac * cfg.max_steps))
    return 1.0 if n == 0 else min(1.0, step / n)


# ------------------------------------------------------------------------------------- losses
def _bce(logits: torch.Tensor, target: float) -> torch.Tensor:
    logits = logits.float()
    return F.binary_cross_entropy_with_logits(logits, torch.full_like(logits, target))


def decode_pair(vae: ConvVAE, x: torch.Tensor):
    """(x_rec, x_prior, mu, logvar). Both code sets are decoded in one batch, so BatchNorm sees both."""
    mu, logvar = (t.float() for t in vae.encode(x))
    z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
    x_rec, x_prior = vae.decode(torch.cat([z, torch.randn_like(z)])).float().chunk(2)
    return x_rec, x_prior, mu, logvar


def discriminator_loss(disc, x, x_rec, x_prior, real_label: float):
    """Loss of the discriminator's turn, and mean P(real) for real and generated images."""
    real, _ = disc(x, return_features=False)
    rec, _ = disc(x_rec.detach(), return_features=False)
    prior, _ = disc(x_prior.detach(), return_features=False)
    loss = _bce(real, real_label) + 0.5 * (_bce(rec, 0.0) + _bce(prior, 0.0))
    p_fake = 0.5 * (torch.sigmoid(rec.float()).mean() + torch.sigmoid(prior.float()).mean())
    return loss, torch.sigmoid(real.float()).mean().detach(), p_fake.detach()


def generator_loss(disc, x, x_rec, x_prior, mu, logvar, cfg: VAEGANConfig, step: int) -> dict:
    """Loss of the encoder and decoder's turn. `pixel` and `gan` are the two weighted groups."""
    rec = F.mse_loss(x_rec, x, reduction="sum") / x.size(0)
    kl = kl_divergence(mu, logvar)
    with torch.no_grad():
        _, f_real = disc(x)
    logit_rec, f_rec = disc(x_rec)
    logit_prior, _ = disc(x_prior, return_features=False)
    adv = 0.5 * (_bce(logit_rec, 1.0) + _bce(logit_prior, 1.0))
    fm = feature_matching_loss([f.float() for f in f_real], [f.float() for f in f_rec])
    gan = ramp(step, cfg) * (cfg.lambda_adv * adv + cfg.lambda_fm * fm)
    return {"total": rec + cfg.beta_kl * kl + gan, "rec": rec, "kl": kl, "adv": adv, "fm": fm, "gan": gan}


def gradient_ratio(losses: dict, x_rec: torch.Tensor, scale: float = 1.0) -> float:
    """|d gan / d x_rec| over |d rec / d x_rec|: how hard the GAN terms pull against the pixel loss.

    Both are multiplied by the loss scale first, so small fp16 gradients do not round to zero."""
    g_gan, = torch.autograd.grad(losses["gan"] * scale, x_rec, retain_graph=True)
    g_rec, = torch.autograd.grad(losses["rec"] * scale, x_rec, retain_graph=True)
    return float(g_gan.norm() / g_rec.norm().clamp_min(1e-12))


# --------------------------------------------------------------------------------- evaluation
def sample_fitted(vae, train_x, n: int, device, seed: int = 0) -> torch.Tensor:
    """n uint8 images decoded from one Gaussian fitted to the TRAIN codes of this encoder."""
    fit = fit_global_gaussian(encode_mu(vae, train_x, device))
    return decode_latents_to_uint8(vae, sample_gaussian(fit, n, np.random.default_rng(seed)), device)


def save_samples(x_uint8: torch.Tensor, path: str, side: int = 8) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    Image.fromarray(_make_mosaic(_to_hwc(x_uint8[:side * side]), side, side)).save(path)
    return path


def pixel_diversity(x_uint8: torch.Tensor) -> float:
    """Mean over pixels of the standard deviation across images. Near 0 means identical images."""
    return float((x_uint8.float() / 255.0).std(dim=0).mean())


def selection_key(fid: float, recon_mse: float, max_recon_mse: float) -> tuple:
    """Smaller is better: first the reconstruction limit, then FID."""
    return (recon_mse > max_recon_mse, fid)


def failure_signs(history: list) -> list:
    """Failure modes visible in the last quarter of the log, in words, for the run record."""
    tail = history[-max(1, len(history) // 4):]
    signs = []
    if np.mean([h["p_real"] for h in tail]) > 0.95 and np.mean([h["p_fake"] for h in tail]) < 0.05:
        signs.append("discriminator dominance: P(real) > 0.95 on real and < 0.05 on generated images")
    ratios = [h["diversity_ratio"] for h in history if h.get("diversity_ratio") is not None]
    if ratios and ratios[-1] < 0.5:
        signs.append(f"possible mode collapse: pixel diversity is {ratios[-1]:.2f} of TRAIN")
    return signs


# ---------------------------------------------------------------------------------- main loop
def train_vaegan(run_id: str, cfg: VAEGANConfig, data, vae_ckpt: str, *, ckpt_dir: str, runs_dir: str,
                 fid_fn, member: str, fig_dir: str = None, seed: int = 42, device=None, max_session_steps: int = None,
                 benchmark_steps: int = None) -> dict:
    """Train one run to the end, or resume it from last.pt. Returns the run record.

    fid_fn(images_uint8) -> FID against TRAIN.
    fig_dir: 64 samples of the latest FID point go to vaegan_samples_<run_id>.png, also for runs that fail.
    max_session_steps: stop early with the state saved (status stays 'running').
    benchmark_steps: timing only; writes no checkpoint and is recorded as bench_<run_id>.
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = os.path.join(ckpt_dir, run_id)
    last_path, best_path = os.path.join(run_dir, "last.pt"), os.path.join(run_dir, "best.pt")
    rec = RunRecord(f"bench_{run_id}" if benchmark_steps else run_id, runs_dir)
    if not benchmark_steps and rec["status"] in FINISHED and os.path.exists(best_path):
        print(f"[{run_id}] already {rec['status']} - skipping")
        return rec.data

    rec.update(member=member, commit_hash=get_git_hash(), seed=seed, failure_notes="",
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
               status="benchmark" if benchmark_steps else "running",
               config={"model": {"name": "convvae_vaegan"}, "init_from": os.path.basename(vae_ckpt), **asdict(cfg)})
    if benchmark_steps:
        rec.update(total_train_time_sec=0.0)
    rec.save()
    try:
        return _train(run_id, cfg, data, vae_ckpt, rec, run_dir, last_path, best_path, fid_fn, fig_dir,
                      seed, device, max_session_steps, benchmark_steps)
    except Exception:
        rec.update(status="failed", failure_notes=traceback.format_exc()[-2000:])
        rec.save()
        raise


def _train(run_id, cfg, data, vae_ckpt, rec, run_dir, last_path, best_path, fid_fn, fig_dir,
           seed, device, max_session_steps, benchmark_steps):
    _seed_all(seed)
    vae = load_vae(vae_ckpt, device)
    disc = Discriminator(use_spectral_norm=cfg.spectral_norm).to(device)
    opt_vae = torch.optim.Adam(vae.parameters(), lr=cfg.lr_vae, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=cfg.lr_d, betas=(0.5, 0.999))
    batcher = StepBatcher(data.train_x, data.train_y, cfg.batch_size, seed=seed, augment=False)
    use_amp = cfg.amp and device.type == "cuda"
    scaler_vae, scaler_d = (torch.amp.GradScaler(device.type, enabled=use_amp) for _ in range(2))
    fp16 = lambda: torch.autocast(device.type, dtype=torch.float16, enabled=use_amp)
    parts = {"vae": vae, "disc": disc, "opt_vae": opt_vae, "opt_d": opt_d, "batcher": batcher,
             "scaler_vae": scaler_vae, "scaler_d": scaler_d}

    step, history, best = 0, [], None
    if not benchmark_steps and os.path.exists(last_path):
        st = torch.load(last_path, map_location=device, weights_only=False)
        for name, part in parts.items():
            part.load_state_dict(st[name])
        _set_rng_state(st["rng"])
        step, history, best = st["step"], st["history"], st["best"]
        rec.update(total_train_time_sec=st["train_time"], fid_time_sec=st["fid_time"])
        print(f"[{run_id}] resumed at step {step}")
    fid_time = float(rec.get("fid_time_sec") or 0.0)
    train_diversity = pixel_diversity(data.train_x[:2048])

    def save_last():
        _atomic_save({**{n: p.state_dict() for n, p in parts.items()}, "rng": _get_rng_state(), "step": step,
                      "history": history, "best": best, "train_time": rec["total_train_time_sec"],
                      "fid_time": fid_time}, last_path)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sums, n_sum, diverged, session_steps = {}, 0, False, 0
    stop_at = benchmark_steps or cfg.max_steps
    mark = time.time()

    def flush_time():
        nonlocal mark
        if device.type == "cuda":
            torch.cuda.synchronize()
            rec.note_peak_mb(torch.cuda.max_memory_allocated() / 1024 ** 2)
        rec.add_time(time.time() - mark)
        mark = time.time()

    while step < stop_at:
        vae.train(); disc.train()
        x, _ = batcher.next_batch()
        with fp16():
            x_rec, x_prior, mu, logvar = decode_pair(vae, x)

        # turn 1: the discriminator
        with fp16():
            d_loss, p_real, p_fake = discriminator_loss(disc, x, x_rec, x_prior, cfg.real_label)
        opt_d.zero_grad(set_to_none=True)
        scaler_d.scale(d_loss).backward()
        scaler_d.step(opt_d)
        scaler_d.update()

        # turn 2: the encoder and decoder; the discriminator only passes the gradient on
        disc.requires_grad_(False)
        with fp16():
            g = generator_loss(disc, x, x_rec, x_prior, mu, logvar, cfg, step)
        logging = (step + 1) % cfg.log_every == 0
        ratio = gradient_ratio(g, x_rec, scaler_vae.get_scale()) if logging else None
        opt_vae.zero_grad(set_to_none=True)
        scaler_vae.scale(g["total"]).backward()
        scaler_vae.step(opt_vae)
        scaler_vae.update()
        disc.requires_grad_(True)

        step += 1
        session_steps += 1
        now = {"d_loss": d_loss, "p_real": p_real, "p_fake": p_fake, **{k: g[k] for k in ("total", "rec", "kl", "adv", "fm")}}
        for k, v in now.items():
            sums[k] = sums.get(k, 0.0) + v.detach()
        n_sum += 1

        if logging:
            entry = {"step": step, **{k: round(float(v) / n_sum, 5) for k, v in sums.items()},
                     "grad_ratio": round(ratio, 4), "fid": None, "val_recon_mse": None, "diversity_ratio": None}
            sums, n_sum = {}, 0
            if not all(math.isfinite(entry[k]) for k in ("d_loss", "total", "rec", "kl", "adv")):
                diverged = True
                rec.update(failure_notes=f"non-finite loss before step {step}")
                break
            history.append(entry)

        if not benchmark_steps and (step % cfg.fid_every == 0 or step == cfg.max_steps):
            flush_time()
            imgs = sample_fitted(vae, data.train_x, cfg.n_fid_train, device)
            fid = float(fid_fn(imgs))
            mse = compute_val_recon_mse(vae, data.val_x, device)["val_recon_mse"]
            if fig_dir:
                save_samples(imgs, os.path.join(fig_dir, f"vaegan_samples_{run_id}.png"))
            if not history or history[-1]["step"] != step:
                raise ValueError("fid_every and max_steps must be multiples of log_every")
            history[-1].update(fid=round(fid, 3), val_recon_mse=round(mse, 6),
                               diversity_ratio=round(pixel_diversity(imgs) / train_diversity, 3))
            if best is None or selection_key(fid, mse, cfg.max_recon_mse) < selection_key(best["fid"], best["val_recon_mse"], cfg.max_recon_mse):
                best = {"step": step, "fid": round(fid, 3), "val_recon_mse": round(mse, 6)}
                _atomic_save({"model_state_dict": vae.state_dict(), "discriminator_state_dict": disc.state_dict(),
                              "config": {"run_id": run_id, "latent_dim": cfg.latent_dim}, "seed": seed, **best}, best_path)
            fid_time += time.time() - mark
            mark = time.time()
            rec.update(history=history, fid_time_sec=round(fid_time, 1))
            rec.save()
            print(f"[{run_id}] step {step}: FID {fid:.1f} | VAL MSE {mse:.5f} | P(real) real {history[-1]['p_real']:.2f} "
                  f"fake {history[-1]['p_fake']:.2f} | grad ratio {history[-1]['grad_ratio']:.2f}")

        cut = max_session_steps is not None and session_steps >= max_session_steps and step < cfg.max_steps
        if not benchmark_steps and (step % cfg.ckpt_every == 0 or cut):
            flush_time()
            save_last()
            rec.save()
        if cut:
            print(f"[{run_id}] session cut at step {step}; run the same call again to resume")
            return rec.data

    flush_time()
    if benchmark_steps:
        s = rec["total_train_time_sec"] / max(1, session_steps)
        rec.update(s_per_step=round(s, 5), projected_min_for_max_steps=round(s * cfg.max_steps / 60, 1))
        rec.save()
        print(f"[{run_id}] BENCHMARK {s:.3f} s/step -> {s * cfg.max_steps / 60:.0f} min per run, without FID")
        return rec.data

    if best is None:  # diverged before the first FID point: there is no usable checkpoint
        rec.update(status="failed", history=history)
        rec.save()
        return rec.data
    notes = [rec["failure_notes"]] if diverged else []
    rec.update(status="diverged" if diverged else "completed", history=history, steps_run=step,
               selected_step=best["step"], fid_2048=best["fid"], val_recon_mse=best["val_recon_mse"],
               meets_recon_limit=best["val_recon_mse"] <= cfg.max_recon_mse,
               failure_notes="; ".join(notes + failure_signs(history)),
               params=sum(p.numel() for p in vae.parameters()),
               params_discriminator=sum(p.numel() for p in disc.parameters()))
    torch.load(best_path, map_location="cpu", weights_only=False)  # it must at least be readable; the notebook checks Drive's own copy after a remount
    rec.save()
    if os.path.exists(last_path):
        os.remove(last_path)
    print(f"[{run_id}] {rec['status']}: FID {best['fid']:.1f} at step {best['step']}, VAL MSE {best['val_recon_mse']:.5f}"
          + (f" | {rec['failure_notes']}" if rec["failure_notes"] else ""))
    return rec.data
