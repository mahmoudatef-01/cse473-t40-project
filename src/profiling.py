"""Cost profiling for Table 2.6: parameters, inference/generation time per image, peak GPU memory.

Timing protocol (identical for every model so the numbers are comparable): batch of 128 random
64x64 images, eval mode, fp16 autocast on CUDA, 10 warm-up + 50 timed iterations, CUDA-synchronised.
Training time and peak *training* memory come from the run JSONs, not from here.

CLI:  python -m src.profiling --ckpt-dir <dir> [--ckpt-dir <dir2>] --out-dir results/profiles
                              [--include "cls_*,vae_*,m2_*"]
"""
import argparse
import fnmatch
import glob
import json
import os
import time

import torch

from src.vae import ConvVAE


def count_params(model: torch.nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def measure_ms_per_image(fn, make_input, device, batch_size=128, amp=True, warmup=10, iters=50) -> float:
    """Average milliseconds per image of fn(make_input(batch_size))."""
    device = torch.device(device)
    use_amp = amp and device.type == "cuda"
    x = make_input(batch_size).to(device)
    for _ in range(warmup):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            fn(x)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            fn(x)
    _sync(device)
    return (time.perf_counter() - t0) / (iters * batch_size) * 1000.0


def measure_inference_ms(model, device, batch_size=128, amp=True, size=64, **kw) -> float:
    model = model.to(device).eval()
    return measure_ms_per_image(model, lambda b: torch.rand(b, 3, size, size), device, batch_size, amp, **kw)


def measure_generation_ms(decode_fn, latent_dim: int, device, batch_size=128, amp=True, **kw) -> float:
    return measure_ms_per_image(decode_fn, lambda b: torch.randn(b, latent_dim), device, batch_size, amp, **kw)


@torch.no_grad()
def measure_peak_mb(fn, make_input, device, batch_size=128, amp=True) -> float:
    device = torch.device(device)
    if device.type != "cuda":
        return 0.0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x = make_input(batch_size).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        fn(x)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def _hardware(device) -> str:
    return torch.cuda.get_device_name(0) if torch.device(device).type == "cuda" else "CPU"


def profile_classifier(name, model, device, batch_size=128, amp=True, warmup=10, iters=50) -> dict:
    model = model.to(device).eval()
    total, trainable = count_params(model)
    mk = lambda b: torch.rand(b, 3, 64, 64)
    return {
        "name": name,
        "kind": "classifier",
        "params": total,
        "params_trainable": trainable,
        "infer_ms_per_img": round(measure_ms_per_image(model, mk, device, batch_size, amp, warmup, iters), 5),
        "peak_infer_mb": round(measure_peak_mb(model, mk, device, batch_size, amp), 2),
        "hardware": _hardware(device),
        "batch_size": batch_size,
        "amp_fp16": bool(amp and torch.device(device).type == "cuda"),
        "torch": torch.__version__,
    }


def profile_vae(name, vae: ConvVAE, device, batch_size=128, amp=True, warmup=10, iters=50) -> dict:
    vae = vae.to(device).eval()
    total, trainable = count_params(vae)
    enc = lambda x: vae.encode(x)[0]
    mk_img = lambda b: torch.rand(b, 3, 64, 64)
    mk_z = lambda b: torch.randn(b, vae.latent_dim)
    return {
        "name": name,
        "kind": "vae",
        "params": total,
        "params_trainable": trainable,
        "encode_ms_per_img": round(measure_ms_per_image(enc, mk_img, device, batch_size, amp, warmup, iters), 5),
        "generation_ms_per_img": round(measure_ms_per_image(vae.decode, mk_z, device, batch_size, amp, warmup, iters), 5),
        "peak_infer_mb": round(measure_peak_mb(vae.decode, mk_z, device, batch_size, amp), 2),
        "hardware": _hardware(device),
        "batch_size": batch_size,
        "amp_fp16": bool(amp and torch.device(device).type == "cuda"),
        "torch": torch.__version__,
    }


def profile_checkpoint(path: str, device, name: str = None, **timing) -> dict:
    """Profile any checkpoint in this repo: M1 VAE, M1 classifier, or M2 (has a model spec)."""
    from src.classifier import DownstreamClassifier
    from src.models.registry import build_model

    ck = torch.load(path, map_location="cpu", weights_only=False)
    if name is None:
        name = os.path.basename(os.path.dirname(path)) if os.path.basename(path) == "best.pt" \
            else os.path.basename(path).replace("_best.pt", "").replace(".pt", "")
    if "spec" in ck:
        model = build_model(ck["spec"], load_init=False)
        model.load_state_dict(ck["model_state_dict"])
        return profile_classifier(name, model, device, **timing)
    cfg = ck.get("config", {})
    run_id = str(cfg.get("run_id", name))
    if run_id.startswith("vae_"):
        vae = ConvVAE(latent_dim=int(cfg["latent_dim"]))
        vae.load_state_dict(ck["model_state_dict"])
        return profile_vae(name, vae, device, **timing)
    if run_id.startswith("cls_"):
        model = DownstreamClassifier(latent_dim=int(ck["latent_dim"]), freeze_encoder=(cfg.get("regime") == "frozen"))
        model.load_state_dict(ck["model_state_dict"])
        return profile_classifier(name, model, device, **timing)
    raise ValueError(f"Unrecognised checkpoint format: {path}")


def find_checkpoints(ckpt_dirs, include=None):
    """Flat M1 files (*_best.pt) and M2 files (<run_id>/best.pt) matching the include patterns."""
    patterns = [p.strip() for p in (include or "*").split(",") if p.strip()]
    found = []
    for d in ckpt_dirs:
        for p in sorted(glob.glob(os.path.join(d, "*_best.pt")) + glob.glob(os.path.join(d, "*", "best.pt"))):
            nm = os.path.basename(os.path.dirname(p)) if os.path.basename(p) == "best.pt" \
                else os.path.basename(p).replace("_best.pt", "")
            if any(fnmatch.fnmatch(nm, pat) for pat in patterns):
                found.append((nm, p))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", action="append", required=True)
    ap.add_argument("--out-dir", default="results/profiles")
    ap.add_argument("--include", default="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for nm, p in find_checkpoints(args.ckpt_dir, args.include):
        try:
            prof = profile_checkpoint(p, args.device, name=nm)
        except Exception as exc:  # keep going; report which checkpoint failed
            print(f"[profiling] SKIP {nm}: {type(exc).__name__}: {exc}")
            continue
        out = os.path.join(args.out_dir, f"{nm}.json")
        tmp = out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(prof, f, indent=2)
        os.replace(tmp, out)
        print(f"[profiling] {nm}: params={prof['params']:,}")


if __name__ == "__main__":
    main()
