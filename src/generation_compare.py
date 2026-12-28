"""Step 4 - lock the VAE-GAN run, compare it with the M1 VAE, and lock the generator of Step 5.

Both models go through the same steps: encode TRAIN, fit one Gaussian to all codes and one per class,
decode, and measure. The random numbers are the same for both, so the samples differ only because the
models differ. VAL is used for the reconstruction error only; TEST is never used.
"""
import json
import os
from datetime import datetime, timezone

import numpy as np
import torch

from src.latent_gaussians import (compute_nearest_train, encode_mu, fit_class_gaussians, fit_global_gaussian,
                                  sample_class_balanced, sample_gaussian, sample_prior, summarize_distances)
from src.run_logger import get_git_hash
from src.vae_gen_eval import (compute_classifier_agreement, compute_val_recon_mse, decode_latents_to_uint8,
                              predict_classes)
from src.vaegan_train import pixel_diversity, selection_key

VAE_RUN = "vae_run3_z128"


def _lock(path: str, content: dict) -> dict:
    """Write a decision once. An existing lock is returned unchanged."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    content = {"locked_utc": datetime.now(timezone.utc).isoformat(), "commit_hash": get_git_hash(), **content}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(content, f, indent=2)
    return content


def lock_vaegan(cfg: dict, runs_dir: str, out_path: str) -> dict:
    """Choose the VAE-GAN run: lowest FID among the runs that respect the reconstruction limit."""
    limit = cfg["vaegan"]["shared"]["max_recon_mse"]
    scores, unfinished = {}, []
    for rid in cfg["vaegan"]["runs"]:
        path = os.path.join(runs_dir, f"{rid}.json")
        rec = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
        if rec.get("status") in ("completed", "diverged"):
            scores[rid] = {"fid_2048": rec["fid_2048"], "val_recon_mse": rec["val_recon_mse"], "step": rec["selected_step"]}
        elif not (rec.get("status") == "failed" and "non-finite" in rec.get("failure_notes", "")):
            unfinished.append(rid)
    if unfinished:
        raise RuntimeError(f"finish these runs before choosing: {unfinished}")
    if not scores:
        raise RuntimeError("every VAE-GAN run failed: there is nothing to choose from")
    best = min(scores, key=lambda r: selection_key(scores[r]["fid_2048"], scores[r]["val_recon_mse"], limit))
    return _lock(out_path, {
        "run_id": best, "scores": scores, "max_recon_mse": limit,
        "meets_recon_limit": scores[best]["val_recon_mse"] <= limit,
        "criterion": "lowest FID against TRAIN (2,048 images) among runs whose VAL reconstruction MSE is within the limit"})


def measure_generator(vae, data, judge, fid_fn, cfg: dict, device) -> tuple:
    """(metrics, images) of one model. `images` holds the uint8 tensors the figures need."""
    c = cfg["compare"]
    n = int(c["n_fid"])
    n_classes = int(data.train_y.max()) + 1
    mu, y = encode_mu(vae, data.train_x, device), data.train_y.cpu().numpy()
    classes = fit_class_gaussians(mu, y, num_classes=n_classes, method=c["class_cov_method"])
    decode = lambda z: decode_latents_to_uint8(vae, z, device)
    rng = lambda k: np.random.default_rng([int(c["seed"]), k])

    fitted = decode(sample_gaussian(fit_global_gaussian(mu), n, rng(0)))
    z_c, y_c = sample_class_balanced(classes, n // n_classes, rng(1))
    by_class = decode(z_c)
    prior = decode(sample_prior(64, mu.shape[1], rng(2)))

    k = min(int(c["copy_check_n"]), n)
    nn_idx, nn_dist = compute_nearest_train(fitted[:k], data.train_x, device)
    pick = torch.as_tensor(np.random.default_rng(int(c["seed"])).choice(len(data.train_x), min(k, len(data.train_x)), replace=False))
    _, real_dist = compute_nearest_train(data.train_x[pick.to(data.train_x.device)], data.train_x, device, exclude_self_indices=pick)

    metrics = {
        "n_generated": n, "fid_fitted": round(fid_fn(fitted), 3), "fid_class_conditional": round(fid_fn(by_class), 3),
        "agreement": compute_classifier_agreement(predict_classes(judge, by_class, device), y_c, n_classes),
        "diversity_ratio": round(pixel_diversity(fitted) / pixel_diversity(data.train_x), 3),
        "copy_check": {"generated": summarize_distances(nn_dist), "train_to_train": summarize_distances(real_dist)},
        **{key: round(v, 6) for key, v in compute_val_recon_mse(vae, data.val_x, device).items() if key != "n_val"},
    }
    images = {"prior": prior, "fitted": fitted[:64], "by_class": by_class, "y_class": y_c, "nn_idx": nn_idx[:16],
              "nn_dist": nn_dist, "real_dist": real_dist}
    return metrics, images


def lock_generator(metrics: dict, vaegan_run: str, out_path: str) -> dict:
    """The generator of Step 5: the model with the lower FID on fitted-Gaussian samples (Table 2.3)."""
    fids = {name: metrics[name]["fid_fitted"] for name in ("vae", "vaegan")}
    best = min(fids, key=fids.get)
    return _lock(out_path, {"generator": best, "run_id": VAE_RUN if best == "vae" else vaegan_run, "fid_fitted": fids,
                            "criterion": "lower FID against TRAIN on samples of the fitted Gaussian"})
