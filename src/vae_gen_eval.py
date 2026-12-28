"""Shared generation evaluation, classifier-agreement, FID/KID, and plotting helpers (Steps 4 & 5)."""
from __future__ import annotations

import csv
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


@torch.no_grad()
def decode_latents_to_uint8(
    model: torch.nn.Module,
    z_np: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    """Decode float32 latent vectors [N, d_z] -> uint8 tensor [N, 3, 64, 64] on CPU."""
    was_training = model.training
    model.eval()
    chunks: List[torch.Tensor] = []
    n = int(z_np.shape[0])
    for i in range(0, n, batch_size):
        zb = torch.from_numpy(z_np[i : i + batch_size]).float().to(device, non_blocking=True)
        imgs = model.decode(zb).clamp(0.0, 1.0)
        imgs_u8 = (imgs * 255.0).round().to(torch.uint8).cpu()
        chunks.append(imgs_u8)
    if was_training:
        model.train()
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def compute_val_recon_mse(
    model: torch.nn.Module,
    val_x_uint8: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, float]:
    """Deterministic VAL reconstruction MSE and PSNR in [0, 1] pixel space (using mu, no noise)."""
    was_training = model.training
    model.eval()
    total_se = 0.0
    total_elems = 0
    for i in range(0, int(val_x_uint8.shape[0]), batch_size):
        xb = val_x_uint8[i : i + batch_size].to(device, non_blocking=True)
        if xb.dtype == torch.uint8:
            xb = xb.float() / 255.0
        mu, _ = model.encode(xb)
        recon = model.decode(mu).clamp(0.0, 1.0)
        total_se += float(F.mse_loss(recon, xb, reduction="sum").item())
        total_elems += int(xb.numel())
    if was_training:
        model.train()
    mse = total_se / max(total_elems, 1)
    psnr = float(-10.0 * math.log10(max(mse, 1e-12)))
    return {"val_recon_mse": float(mse), "val_recon_psnr_db": psnr, "n_val": int(val_x_uint8.shape[0])}


def _save_single_png(args: Tuple[np.ndarray, str]) -> None:
    arr_hwc, path = args
    Image.fromarray(arr_hwc, mode="RGB").save(path, format="PNG")


def save_png_dir(x_uint8: torch.Tensor, out_dir: str, max_workers: int = 4) -> int:
    """Write uint8 NCHW [N, 3, H, W] tensors to out_dir as 00000.png..; skips if exact count exists."""
    os.makedirs(out_dir, exist_ok=True)
    n = int(x_uint8.shape[0])
    existing = [f for f in os.listdir(out_dir) if f.endswith(".png")]
    if len(existing) == n:
        return n
    for f in existing:
        os.remove(os.path.join(out_dir, f))
    arr_nhwc = x_uint8.detach().cpu().permute(0, 2, 3, 1).contiguous().numpy()
    tasks = [(arr_nhwc[i], os.path.join(out_dir, f"{i:05d}.png")) for i in range(n)]
    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            list(ex.map(_save_single_png, tasks))
    else:
        for t in tasks:
            _save_single_png(t)
    return n


def compute_fid_kid(
    gen_dir: str,
    real_dir: str,
    cuda: bool = True,
    kid_subset_size: int = 1000,
    batch_size: int = 128,
) -> Dict:
    """Compute FID and KID via torch-fidelity on directories of PNG images (version-safe kwargs)."""
    import torch_fidelity

    n_gen = len([f for f in os.listdir(gen_dir) if f.endswith(".png")])
    n_real = len([f for f in os.listdir(real_dir) if f.endswith(".png")])
    if n_gen < 2 or n_real < 2:
        raise ValueError(f"Need >=2 PNGs in both dirs, got gen={n_gen}, real={n_real}.")
    ksub = min(int(kid_subset_size), n_gen, n_real)
    metrics = torch_fidelity.calculate_metrics(
        input1=gen_dir,
        input2=real_dir,
        cuda=bool(cuda),
        isc=False,
        fid=True,
        kid=True,
        kid_subset_size=ksub,
        batch_size=int(batch_size),
        verbose=False,
    )
    return {
        "fid": float(metrics["frechet_inception_distance"]),
        "kid_mean": float(metrics["kernel_inception_distance_mean"]),
        "kid_std": float(metrics["kernel_inception_distance_std"]),
        "kid_subset_size": int(ksub),
        "n_gen": int(n_gen),
        "n_real": int(n_real),
        "torch_fidelity_version": getattr(torch_fidelity, "__version__", "unknown"),
    }


def _matrix_sqrt(cov: torch.Tensor) -> torch.Tensor:
    w, v = torch.linalg.eigh(cov)
    return (v * w.clamp_min(0).sqrt()) @ v.T


def frechet_distance(feat: torch.Tensor, mean_ref: torch.Tensor, cov_ref: torch.Tensor, root_ref: torch.Tensor) -> float:
    """|m - m_ref|^2 + tr(C) + tr(C_ref) - 2 tr((C C_ref)^(1/2)), in float64.

    The last trace is taken from the symmetric matrix R C R with R = C_ref^(1/2), which has the same
    eigenvalues as C C_ref and needs no general matrix square root.
    """
    f = feat.double()
    cov = torch.cov(f.T)
    cross = torch.linalg.eigvalsh(root_ref @ cov @ root_ref).clamp_min(0).sqrt().sum()
    return float(((f.mean(0) - mean_ref) ** 2).sum() + cov.trace() + cov_ref.trace() - 2 * cross)


def make_fid_fn(train_x_uint8: torch.Tensor, cuda: bool = True, batch_size: int = 128):
    """fid(images_uint8) -> FID against all TRAIN images.

    The 2,048 Inception features come from torch-fidelity 0.3.0. The distance is computed here because
    that version cannot read its own cache with torch >= 2.6 and fails with recent scipy versions; the
    result agrees with the library. The TRAIN statistics are computed once and kept in memory.
    """
    from torch_fidelity.utils import create_feature_extractor

    dev = torch.device("cuda" if cuda else "cpu")
    inception = create_feature_extractor("inception-v3-compat", ["2048"], cuda=cuda, verbose=False)

    @torch.no_grad()
    def features(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([inception(x[i:i + batch_size].to(dev))[0].double() for i in range(0, len(x), batch_size)])

    real = features(train_x_uint8)
    mean_ref, cov_ref = real.mean(0), torch.cov(real.T)
    root_ref = _matrix_sqrt(cov_ref)
    return lambda x_uint8: frechet_distance(features(x_uint8), mean_ref, cov_ref, root_ref)


def load_m2_classifier_from_ckpt(ckpt_path: str, device: torch.device) -> Tuple[torch.nn.Module, Dict]:
    """Rebuild a registered Milestone 2 classifier directly from its checkpoint metadata."""
    from src.models.registry import build_model

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unexpected checkpoint object type at {ckpt_path}: {type(ckpt)}")

    spec = ckpt.get("model_spec") or ckpt.get("spec")
    if spec is None and isinstance(ckpt.get("config"), dict):
        spec = ckpt["config"].get("model")
    if spec is None or "name" not in spec:
        raise KeyError(
            f"Could not find model spec in checkpoint {ckpt_path}. Available keys: {list(ckpt.keys())}"
        )

    state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt.get("model")
    if state is None:
        raise KeyError(
            f"Could not find state_dict in checkpoint {ckpt_path}. Available keys: {list(ckpt.keys())}"
        )

    model = build_model(spec, load_init=False).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, spec


@torch.no_grad()
def predict_classes(
    clf: torch.nn.Module,
    x_uint8: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Predict argmax class labels on uint8 [N, 3, 64, 64] images (scaled to [0, 1] as in src/data.py)."""
    clf.eval()
    preds: List[np.ndarray] = []
    for i in range(0, int(x_uint8.shape[0]), batch_size):
        xb = x_uint8[i : i + batch_size].to(device, non_blocking=True)
        if xb.dtype == torch.uint8:
            xb = xb.float() / 255.0
        logits = clf(xb)
        preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def prediction_distribution_stats(preds: np.ndarray, num_classes: int = 10) -> Dict:
    """Class histogram and normalized entropy (1.0 = uniform, 0.0 = total mode collapse)."""
    counts = np.bincount(np.asarray(preds, dtype=np.int64), minlength=num_classes)[:num_classes]
    probs = counts / max(counts.sum(), 1)
    nz = probs[probs > 0]
    entropy = float(-(nz * np.log(nz)).sum())
    norm_entropy = float(entropy / math.log(num_classes)) if num_classes > 1 else 0.0
    return {
        "counts": [int(c) for c in counts],
        "fractions": [round(float(p), 4) for p in probs],
        "entropy_nats": round(entropy, 4),
        "normalized_entropy": round(norm_entropy, 4),
        "min_class_frac": round(float(probs.min()), 4),
        "max_class_frac": round(float(probs.max()), 4),
        "n_active_classes": int((counts > 0).sum()),
    }


def compute_classifier_agreement(
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 10,
) -> Dict:
    """Agreement (%) between generated-image classifier predictions and intended target classes."""
    p = np.asarray(preds, dtype=np.int64)
    t = np.asarray(targets, dtype=np.int64)
    assert len(p) == len(t)
    overall = float((p == t).mean() * 100.0)
    per_class = {}
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for ti, pi in zip(t, p):
        cm[ti, pi] += 1
    for c in range(num_classes):
        mask = t == c
        if mask.sum() > 0:
            per_class[str(c)] = round(float((p[mask] == c).mean() * 100.0), 2)
    return {
        "agreement_pct": round(overall, 2),
        "chance_pct": round(100.0 / num_classes, 2),
        "n_samples": int(len(t)),
        "per_class_agreement_pct": per_class,
        "confusion_matrix": cm.tolist(),
        "pred_dist": prediction_distribution_stats(p, num_classes=num_classes),
    }


def _to_hwc(x_uint8: torch.Tensor) -> np.ndarray:
    arr = x_uint8.detach().cpu().numpy() if isinstance(x_uint8, torch.Tensor) else np.asarray(x_uint8)
    if arr.ndim == 4 and arr.shape[1] == 3:
        arr = np.transpose(arr, (0, 2, 3, 1))
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).round().astype(np.uint8)
    return arr


def _make_mosaic(imgs_hwc: np.ndarray, rows: int, cols: int, pad: int = 2, bg: int = 245) -> np.ndarray:
    h, w, c = imgs_hwc.shape[1:]
    canvas = np.full((rows * h + (rows - 1) * pad, cols * w + (cols - 1) * pad, c), bg, dtype=np.uint8)
    for r in range(rows):
        for col in range(cols):
            idx = r * cols + col
            if idx >= len(imgs_hwc):
                break
            y0 = r * (h + pad)
            x0 = col * (w + pad)
            canvas[y0 : y0 + h, x0 : x0 + w] = imgs_hwc[idx]
    return canvas


def save_prior_vs_fitted_figure(
    x_prior_64: torch.Tensor,
    x_fitted_64: torch.Tensor,
    out_path: str,
    title_prefix: str = "M1 ConvVAE (d_z=128)",
    fid_prior: Optional[float] = None,
    fid_fitted: Optional[float] = None,
    side: int = 8,
) -> None:
    """Save 64 N(0, I) prior samples vs 64 global fitted-Gaussian samples side by side."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    m_prior = _make_mosaic(_to_hwc(x_prior_64)[: side * side], side, side, pad=2, bg=245)
    m_fit = _make_mosaic(_to_hwc(x_fitted_64)[: side * side], side, side, pad=2, bg=245)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.6), dpi=150)
    t_left = f"Standard Prior N(0, I) (n={side*side})"
    t_right = f"Fitted Global Gaussian (n={side*side})"
    if fid_prior is not None:
        t_left += f"\nFID={fid_prior:.2f}"
    if fid_fitted is not None:
        t_right += f"\nFID={fid_fitted:.2f}"

    axes[0].imshow(m_prior)
    axes[0].set_title(t_left, fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(m_fit)
    axes[1].set_title(t_right, fontsize=11, fontweight="bold")
    axes[1].axis("off")

    fig.suptitle(f"{title_prefix}: Isotropic Prior vs. Fitted TRAIN-mu Gaussian", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_class_grid_figure(
    x_by_class: torch.Tensor,
    class_names: List[str],
    out_path: str,
    per_class: int = 8,
    agreement_per_class: Optional[Dict[str, float]] = None,
    title: str = "M1 ConvVAE Class-Conditional Samples (Ledoit-Wolf Gaussians on TRAIN mu)",
) -> None:
    """Save 10 x `per_class` class-conditional image grid with class names on y-axis."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    imgs = _to_hwc(x_by_class)
    n_cls = len(class_names)
    fig, axes = plt.subplots(n_cls, 1, figsize=(per_class * 1.15 + 2.4, n_cls * 1.18 + 0.9), dpi=150)
    if n_cls == 1:
        axes = [axes]
    for c in range(n_cls):
        row_imgs = imgs[c * per_class : (c + 1) * per_class]
        strip = _make_mosaic(row_imgs, 1, per_class, pad=2, bg=245)
        axes[c].imshow(strip)
        axes[c].set_xticks([])
        axes[c].set_yticks([])
        lbl = f"{c}: {class_names[c]}"
        if agreement_per_class and str(c) in agreement_per_class:
            lbl += f"\n({agreement_per_class[str(c)]:.1f}%)"
        axes[c].set_ylabel(lbl, rotation=0, ha="right", va="center", fontsize=9.5, labelpad=8)
        for sp in axes[c].spines.values():
            sp.set_visible(False)
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0.14, 0, 1, 0.975])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_copy_check_figure(
    x_gen_disp: torch.Tensor,
    x_nn_train_disp: torch.Tensor,
    dists_disp: np.ndarray,
    all_gen_dists: np.ndarray,
    all_real_loo_dists: np.ndarray,
    out_path: str,
    title: str = "M1 ConvVAE Nearest-TRAIN Copy Check (Pixel L2 in [0, 1])",
) -> None:
    """Pair 16 generated images (top) with their nearest real TRAIN images (bottom) + distance histogram."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    g = _to_hwc(x_gen_disp)
    r = _to_hwc(x_nn_train_disp)
    k = len(g)
    cols = 8
    rows_pairs = int(math.ceil(k / cols))

    fig = plt.figure(figsize=(14.5, 2.7 * rows_pairs + 3.4), dpi=150)
    gs = fig.add_gridspec(rows_pairs * 2 + 1, cols, height_ratios=[1, 1] * rows_pairs + [1.45], hspace=0.35, wspace=0.08)

    for idx in range(k):
        pr = idx // cols
        pc = idx % cols
        ax_g = fig.add_subplot(gs[pr * 2, pc])
        ax_g.imshow(g[idx])
        ax_g.set_title(f"Gen #{idx}", fontsize=7.5, pad=2)
        ax_g.axis("off")

        ax_r = fig.add_subplot(gs[pr * 2 + 1, pc])
        ax_r.imshow(r[idx])
        ax_r.set_title(f"NN d={dists_disp[idx]:.2f}", fontsize=7.5, pad=2)
        ax_r.axis("off")

    ax_h = fig.add_subplot(gs[-1, :])
    bins = np.linspace(
        min(all_gen_dists.min(), all_real_loo_dists.min()),
        max(all_gen_dists.max(), all_real_loo_dists.max()),
        35,
    )
    ax_h.hist(all_real_loo_dists, bins=bins, alpha=0.55, density=True, label=f"TRAIN -> nearest other TRAIN (med={np.median(all_real_loo_dists):.2f})")
    ax_h.hist(all_gen_dists, bins=bins, alpha=0.55, density=True, label=f"Generated -> nearest TRAIN (med={np.median(all_gen_dists):.2f})")
    ax_h.set_xlabel("Euclidean Pixel-Space Distance (L2 over 64x64x3 in [0, 1])", fontsize=9.5)
    ax_h.set_ylabel("Density", fontsize=9.5)
    ax_h.legend(fontsize=9)
    ax_h.grid(alpha=0.25)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.985)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_table_2_3(metrics_json_path: str, out_csv_path: str) -> None:
    """Build Table 2.3 CSV strictly from the Step 4 JSON metrics file."""
    with open(metrics_json_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    os.makedirs(os.path.dirname(out_csv_path) or ".", exist_ok=True)
    fieldnames = [
        "Model",
        "Sampling",
        "N_Gen",
        "FID_vs_TRAIN",
        "KID_Mean",
        "KID_Std",
        "Classifier_Agreement_Pct",
        "Pred_Norm_Entropy",
        "Val_Recon_MSE",
        "Val_Recon_PSNR_dB",
        "Active_Units_Train",
        "NN_L2_Min",
        "NN_L2_Median",
        "Torch_Fidelity_Version",
        "Notes",
    ]
    rows = []
    primary_clf = m.get("primary_classifier_id", "")
    for key, label in [
        ("prior", "Standard Prior N(0, I)"),
        ("global_fitted", "Global Fitted Gaussian (Cholesky)"),
        ("class_cond", "Class-Conditional Gaussians (Ledoit-Wolf)"),
    ]:
        fid_d = m.get("fid_kid", {}).get(key, {})
        ag_d = m.get("classifier_agreement", {}).get(primary_clf, {}).get(key, {})
        cc_d = m.get("copy_check", {}).get(key, {})
        rows.append({
            "Model": "M1 ConvVAE (vae_run3_z128_best.pt)",
            "Sampling": label,
            "N_Gen": fid_d.get("n_gen", ""),
            "FID_vs_TRAIN": round(fid_d["fid"], 4) if "fid" in fid_d else "",
            "KID_Mean": round(fid_d["kid_mean"], 6) if "kid_mean" in fid_d else "",
            "KID_Std": round(fid_d["kid_std"], 6) if "kid_std" in fid_d else "",
            "Classifier_Agreement_Pct": ag_d.get("agreement_pct", "") if key == "class_cond" else "",
            "Pred_Norm_Entropy": ag_d.get("normalized_entropy", ag_d.get("pred_dist", {}).get("normalized_entropy", "")),
            "Val_Recon_MSE": round(m["val_recon"]["val_recon_mse"], 6) if "val_recon" in m else "",
            "Val_Recon_PSNR_dB": round(m["val_recon"]["val_recon_psnr_db"], 2) if "val_recon" in m else "",
            "Active_Units_Train": m.get("active_units_train", ""),
            "NN_L2_Min": round(cc_d["min"], 3) if "min" in cc_d else "",
            "NN_L2_Median": round(cc_d["median"], 3) if "median" in cc_d else "",
            "Torch_Fidelity_Version": fid_d.get("torch_fidelity_version", ""),
            "Notes": f"judge={primary_clf}" if primary_clf else "",
        })
    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
