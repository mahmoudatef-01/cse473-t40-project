"""Latent-space Gaussian fitting, sampling, and pixel-space copy-check utilities.

Shared by:
  - Step 4: M1 ConvVAE generation (global + per-class Gaussians on full TRAIN mu).
  - Step 5: VAE-GAN generation (re-fitted on VAE-GAN TRAIN mu).
  - Step 6: Synthetic augmentation (per-class Ledoit-Wolf / diagonal on 10% or 100% TRAIN mu).

Leakage rule: always fit on TRAIN latent means (mu) only. Never pass VAL or TEST to fit_*.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.covariance import LedoitWolf


@torch.no_grad()
def encode_mu(
    vae_model: torch.nn.Module,
    x_uint8: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Encode uint8 [N, 3, 64, 64] images in [0, 1] scale to deterministic latent mean mu [N, d_z]."""
    was_training = vae_model.training
    vae_model.eval()
    mus: List[np.ndarray] = []
    n = int(x_uint8.shape[0])
    for i in range(0, n, batch_size):
        xb = x_uint8[i : i + batch_size].to(device, non_blocking=True)
        if xb.dtype == torch.uint8:
            xb = xb.float() / 255.0
        mu, _ = vae_model.encode(xb)
        mus.append(mu.detach().float().cpu().numpy())
    if was_training:
        vae_model.train()
    out = np.concatenate(mus, axis=0)
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite values detected in encoded latent means (mu).")
    return out


def cholesky_with_jitter(
    cov: np.ndarray,
    jitter_init: float = 1e-6,
    max_tries: int = 10,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute lower-triangular Cholesky factor of a symmetric covariance matrix with escalating jitter."""
    cov64 = 0.5 * (np.asarray(cov, dtype=np.float64) + np.asarray(cov, dtype=np.float64).T)
    d = cov64.shape[0]
    eye = np.eye(d, dtype=np.float64)
    try:
        chol = np.linalg.cholesky(cov64)
        return cov64, chol, 0.0
    except np.linalg.LinAlgError:
        pass
    for k in range(max_tries):
        jitter = float(jitter_init) * (10.0 ** k)
        try:
            reg = cov64 + jitter * eye
            chol = np.linalg.cholesky(reg)
            return reg, chol, jitter
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError(f"Cholesky failed even with jitter up to {jitter_init * 10**(max_tries - 1):.1e}.")


def fit_global_gaussian(
    mu: np.ndarray,
    jitter_init: float = 1e-6,
    max_tries: int = 10,
    source_split: str = "train",
) -> Dict:
    """Fit a full-covariance Gaussian N(m, Sigma) to TRAIN latent means mu [N, d_z]."""
    x = np.asarray(mu, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2-D mu with N >= 2, got shape {x.shape}.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite values in mu passed to fit_global_gaussian.")
    mean = x.mean(axis=0)
    cov_raw = np.cov(x, rowvar=False, ddof=1)
    if cov_raw.ndim == 0:
        cov_raw = cov_raw.reshape(1, 1)
    cov, chol, jitter = cholesky_with_jitter(cov_raw, jitter_init=jitter_init, max_tries=max_tries)
    eigvals = np.linalg.eigvalsh(cov)
    cond = float(eigvals.max() / max(eigvals.min(), 1e-18))
    return {
        "mean": mean,
        "cov": cov,
        "chol": chol,
        "jitter": float(jitter),
        "cond": cond,
        "min_eig": float(eigvals.min()),
        "max_eig": float(eigvals.max()),
        "n_samples": int(x.shape[0]),
        "latent_dim": int(x.shape[1]),
        "method": "empirical_cholesky",
        "source_split": str(source_split),
    }


def fit_class_gaussians(
    mu: np.ndarray,
    y: np.ndarray,
    num_classes: int = 10,
    method: str = "ledoit_wolf",
    jitter_init: float = 1e-6,
    max_tries: int = 10,
    source_split: str = "train",
) -> Dict[int, Dict]:
    """Fit one Gaussian per class on TRAIN latent means mu [N, d_z] and integer labels y [N].

    method:
      - 'ledoit_wolf': sklearn LedoitWolf shrinkage covariance (well-conditioned even when N_c < d_z).
      - 'diagonal': diagonal variance matrix (fallback / low-sample option).
    """
    x = np.asarray(mu, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64)
    if x.ndim != 2 or labels.ndim != 1 or len(x) != len(labels):
        raise ValueError(f"Mismatched shapes: mu={x.shape}, y={labels.shape}.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite values in mu passed to fit_class_gaussians.")
    if method not in ("ledoit_wolf", "diagonal"):
        raise ValueError(f"Unsupported method '{method}'. Choose 'ledoit_wolf' or 'diagonal'.")

    fitted: Dict[int, Dict] = {}
    for c in range(num_classes):
        xc = x[labels == c]
        if len(xc) < 2:
            raise ValueError(f"Class {c} has only {len(xc)} samples; need >= 2.")
        mean = xc.mean(axis=0)
        if method == "ledoit_wolf":
            lw = LedoitWolf(store_precision=False, assume_centered=False).fit(xc)
            cov_raw = lw.covariance_
            shrinkage = float(lw.shrinkage_)
        else:
            var = np.maximum(xc.var(axis=0, ddof=1), float(jitter_init))
            cov_raw = np.diag(var)
            shrinkage = 1.0
        cov, chol, jitter = cholesky_with_jitter(cov_raw, jitter_init=jitter_init, max_tries=max_tries)
        eigvals = np.linalg.eigvalsh(cov)
        cond = float(eigvals.max() / max(eigvals.min(), 1e-18))
        fitted[c] = {
            "mean": mean,
            "cov": cov,
            "chol": chol,
            "jitter": float(jitter),
            "shrinkage": shrinkage,
            "cond": cond,
            "min_eig": float(eigvals.min()),
            "max_eig": float(eigvals.max()),
            "n_samples": int(len(xc)),
            "latent_dim": int(xc.shape[1]),
            "method": method,
            "source_split": str(source_split),
        }
    return fitted


def sample_gaussian(params: Dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n latent vectors [n, d_z] float32 from a fitted Gaussian dict."""
    mean = np.asarray(params["mean"], dtype=np.float64)
    chol = np.asarray(params["chol"], dtype=np.float64)
    d = mean.shape[0]
    eps = rng.standard_normal(size=(int(n), d))
    z = mean[None, :] + eps @ chol.T
    if not np.all(np.isfinite(z)):
        raise ValueError("Non-finite values generated by sample_gaussian.")
    return z.astype(np.float32)


def sample_prior(n: int, latent_dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n latent vectors [n, d_z] float32 from standard isotropic prior N(0, I)."""
    return rng.standard_normal(size=(int(n), int(latent_dim))).astype(np.float32)


def sample_class_balanced(
    class_params: Dict[int, Dict],
    per_class: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample `per_class` latent vectors from each class in sorted order. Returns (z [C*k, d_z], y [C*k])."""
    zs, ys = [], []
    for c in sorted(class_params.keys()):
        zs.append(sample_gaussian(class_params[c], per_class, rng))
        ys.append(np.full(int(per_class), int(c), dtype=np.int64))
    return np.concatenate(zs, axis=0), np.concatenate(ys, axis=0)


def sample_class_counts(
    class_params: Dict[int, Dict],
    counts_by_class: Dict[int, int],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample exact integer count per class (used by Step 6 augmentation ratios)."""
    zs, ys = [], []
    for c in sorted(counts_by_class.keys()):
        k = int(counts_by_class[c])
        if k <= 0:
            continue
        zs.append(sample_gaussian(class_params[c], k, rng))
        ys.append(np.full(k, int(c), dtype=np.int64))
    if not zs:
        d = next(iter(class_params.values()))["latent_dim"]
        return np.zeros((0, d), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.concatenate(zs, axis=0), np.concatenate(ys, axis=0)


def save_gaussian_fits(
    global_fit: Dict,
    class_fits: Dict[int, Dict],
    npz_path: str,
    meta_path: Optional[str] = None,
) -> None:
    """Persist global and per-class Gaussian fits cleanly without pickle."""
    os.makedirs(os.path.dirname(npz_path) or ".", exist_ok=True)
    arrays = {
        "global_mean": global_fit["mean"],
        "global_cov": global_fit["cov"],
        "global_chol": global_fit["chol"],
    }
    meta = {
        "global": {k: v for k, v in global_fit.items() if k not in ("mean", "cov", "chol")},
        "classes": {},
    }
    for c in sorted(class_fits.keys()):
        cf = class_fits[c]
        arrays[f"c{c}_mean"] = cf["mean"]
        arrays[f"c{c}_cov"] = cf["cov"]
        arrays[f"c{c}_chol"] = cf["chol"]
        meta["classes"][str(c)] = {k: v for k, v in cf.items() if k not in ("mean", "cov", "chol")}
    np.savez(npz_path, **arrays)
    if meta_path is not None:
        os.makedirs(os.path.dirname(meta_path) or ".", exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


def load_gaussian_fits(npz_path: str, meta_path: Optional[str] = None) -> Tuple[Dict, Dict[int, Dict]]:
    """Load global and per-class Gaussian fits saved by save_gaussian_fits."""
    d = np.load(npz_path)
    meta = {}
    if meta_path is not None and os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    global_fit = {
        "mean": d["global_mean"],
        "cov": d["global_cov"],
        "chol": d["global_chol"],
        "latent_dim": int(d["global_mean"].shape[0]),
        **meta.get("global", {}),
    }
    class_ids = sorted({int(k.split("_")[0][1:]) for k in d.files if k.startswith("c") and k.endswith("_mean")})
    class_fits: Dict[int, Dict] = {}
    for c in class_ids:
        class_fits[c] = {
            "mean": d[f"c{c}_mean"],
            "cov": d[f"c{c}_cov"],
            "chol": d[f"c{c}_chol"],
            "latent_dim": int(d[f"c{c}_mean"].shape[0]),
            **meta.get("classes", {}).get(str(c), {}),
        }
    return global_fit, class_fits


@torch.no_grad()
def compute_nearest_train(
    x_query_uint8: torch.Tensor,
    x_ref_uint8: torch.Tensor,
    device: Optional[torch.device] = None,
    chunk_size: int = 256,
    exclude_self_indices: Optional[torch.Tensor] = None,
    shortlist_k: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast & exact pixel-space L2 nearest neighbor in [0, 1] float32.

    Uses fast matrix-multiply squared-distance screening to pick top-k candidates per query,
    then re-scores those k candidates with exact (q - r).norm() to eliminate float32
    catastrophic cancellation (guaranteeing d=0.0 for exact copies).
    If `exclude_self_indices` [Q] is provided (for real-to-real leave-one-out baseline),
    masks out each query's own index before picking neighbors.
    """
    dev = device if device is not None else x_ref_uint8.device
    ref = x_ref_uint8.to(dev)
    ref_flat = (ref.float() / 255.0).reshape(ref.shape[0], -1) if ref.dtype == torch.uint8 else ref.float().reshape(ref.shape[0], -1)
    ref_norm2 = (ref_flat * ref_flat).sum(dim=1)
    k = min(int(shortlist_k), int(ref_flat.shape[0]))

    q_len = int(x_query_uint8.shape[0])
    nn_idx = np.empty(q_len, dtype=np.int64)
    nn_dist = np.empty(q_len, dtype=np.float32)

    for i in range(0, q_len, chunk_size):
        q = x_query_uint8[i : i + chunk_size].to(dev)
        q_flat = (q.float() / 255.0).reshape(q.shape[0], -1) if q.dtype == torch.uint8 else q.float().reshape(q.shape[0], -1)
        q_norm2 = (q_flat * q_flat).sum(dim=1, keepdim=True)
        d2 = (q_norm2 + ref_norm2[None, :] - 2.0 * (q_flat @ ref_flat.T)).clamp_min(0.0)
        if exclude_self_indices is not None:
            self_idx = exclude_self_indices[i : i + chunk_size].to(dev)
            row_idx = torch.arange(q_flat.shape[0], device=dev)
            d2[row_idx, self_idx] = float("inf")
        _, topk_idx = torch.topk(d2, k=k, dim=1, largest=False)
        cand = ref_flat[topk_idx]  # [B, k, D]
        exact_d = torch.linalg.norm(q_flat.unsqueeze(1) - cand, dim=2)  # [B, k]
        best_pos = exact_d.argmin(dim=1)
        row_ar = torch.arange(q_flat.shape[0], device=dev)
        best_idx = topk_idx[row_ar, best_pos]
        best_dist = exact_d[row_ar, best_pos]
        nn_idx[i : i + chunk_size] = best_idx.cpu().numpy()
        nn_dist[i : i + chunk_size] = best_dist.cpu().numpy()

    return nn_idx, nn_dist

def summarize_distances(dists: np.ndarray) -> Dict[str, float]:
    """Summary statistics for NN distance arrays (copy-check diagnostics)."""
    d = np.asarray(dists, dtype=np.float64)
    return {
        "n": int(len(d)),
        "min": float(d.min()),
        "p05": float(np.percentile(d, 5)),
        "median": float(np.median(d)),
        "mean": float(d.mean()),
        "std": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
        "p95": float(np.percentile(d, 95)),
        "max": float(d.max()),
    }
