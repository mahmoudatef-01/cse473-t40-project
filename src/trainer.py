"""Step-budget trainer shared by every Milestone 2 classifier.

Protocol (CLAUDE.md): fixed max_steps (default 5460), batch 128 with drop_last, AMP fp16 on CUDA,
5% linear warm-up then cosine decay (per step), eval on VAL every 91 steps, early stopping with
patience 15 evals on VAL macro-F1, best checkpoint chosen by VAL macro-F1. TEST is evaluated at most
once, at the end, and only when final_test=True.

Resume: last.pt (model, optimiser, scheduler, scaler, step, python/numpy/torch/CUDA RNG, batcher
state, best/patience counters, val_history) is written every `ckpt_every_evals` evals and when a
session is cut short; re-running the same call resumes from it. A run already marked completed is
returned untouched.

Checkpoint layout:  <ckpt_dir>/<run_id>/last.pt  and  <ckpt_dir>/<run_id>/best.pt
"""
import math
import os
import random
import time
import traceback
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src.data import StepBatcher, iter_eval
from src.models.registry import build_model
from src.profiling import count_params
from src.optim_adamw_scratch import AdamWScratch
from src.run_logger import RunRecord, get_git_hash, steps_to_fraction


@dataclass
class TrainConfig:
    max_steps: int = 5460
    batch_size: int = 128
    eval_every: int = 91
    patience: int = 15  # evals without VAL macro-F1 improvement
    warmup_frac: float = 0.05
    amp: bool = True
    grad_clip: float = None  # None = no clipping
    ckpt_every_evals: int = 3
    n_classes: int = 10
    channels_last: bool = False  # NHWC memory format on CUDA: a speed option only, same maths; stored in every run record


MAX_CONSECUTIVE_SKIPS = 200  # fp16 overflow skips in a row before the run is declared diverged


# ----------------------------------------------------------------------------------- metrics
def macro_f1_from_preds(y_true: torch.Tensor, y_pred: torch.Tensor, n_classes: int = 10) -> float:
    """Macro-F1; a class with no true and no predicted samples scores 0 (sklearn zero_division=0)."""
    cm = torch.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).view(n_classes, n_classes).double()
    tp = cm.diag()
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp(min=1), torch.zeros_like(tp))
    return float(f1.mean())


@torch.no_grad()
def evaluate_model(model, x, y, device, batch_size=500, amp=False, n_classes=10) -> dict:
    """Top-1/top-5 (percent), macro-F1 (0-1), mean CE loss and the confusion matrix on (x, y)."""
    model.eval()
    use_amp = amp and device.type == "cuda"
    logits = []
    for xb, _ in iter_eval(x, y, batch_size):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits.append(model(xb.to(device)).float().cpu())
    logits = torch.cat(logits)
    yt = y.cpu()
    pred = logits.argmax(1)
    top5 = logits.topk(min(5, logits.size(1)), dim=1).indices
    cm = torch.bincount(yt * n_classes + pred, minlength=n_classes * n_classes).view(n_classes, n_classes)
    return {
        "top1": float((pred == yt).float().mean()) * 100.0,
        "top5": float((top5 == yt[:, None]).any(1).float().mean()) * 100.0,
        "macro_f1": macro_f1_from_preds(yt, pred, n_classes),
        "loss": float(F.cross_entropy(logits, yt)),
        "cm": cm.tolist(),
    }


# ------------------------------------------------------------------------------ optim/schedule
def build_optimizer(opt_spec: dict, groups: list):
    """opt_spec: {"name": sgd|rmsprop|adam|adamw|adamw_scratch|nadam, "lr": base_lr, ...extra kwargs}.

    groups: [{"params": [...], "lr_scale": s, "no_decay": bool}, ...]; the group lr is base_lr * s and a
    no_decay group gets weight_decay=0 whatever the optimiser setting. Everything not
    given falls back to the PyTorch library default (name them in the report). SGD is always
    Nesterov, momentum 0.9 unless overridden.
    """
    name = opt_spec["name"].lower()
    lr = float(opt_spec["lr"])
    kw = {k: v for k, v in opt_spec.items() if k not in ("name", "lr")}
    if "betas" in kw:
        kw["betas"] = tuple(kw["betas"])
    pg = []
    for g in groups:
        d = {"params": g["params"], "lr": lr * g.get("lr_scale", 1.0)}
        if g.get("no_decay"):  # norms/biases/pos_embed/cls_token: no weight decay (same mask in every study)
            d["weight_decay"] = 0.0
        pg.append(d)
    if name == "sgd":
        kw.setdefault("momentum", 0.9)
        return torch.optim.SGD(pg, lr=lr, nesterov=True, **kw)
    table = {"rmsprop": torch.optim.RMSprop, "adam": torch.optim.Adam,
             "adamw": torch.optim.AdamW, "nadam": torch.optim.NAdam,
             "adamw_scratch": AdamWScratch}  # from-scratch AdamW (src/optim_adamw_scratch.py), used in the optimiser study
    if name not in table:
        raise ValueError(f"unknown optimiser '{name}'")
    return table[name](pg, lr=lr, **kw)


def make_lr_lambda(max_steps: int, warmup_frac: float):
    warm = max(1, int(round(warmup_frac * max_steps)))

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        prog = min(1.0, (step - warm) / max(1, max_steps - warm))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    return f


def _param_groups(model):
    if hasattr(model, "param_groups"):
        return model.param_groups()
    return [{"params": [p for p in model.parameters() if p.requires_grad], "lr_scale": 1.0}]


# ------------------------------------------------------------------------------------- io utils
def _atomic_save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"].cpu())
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"]])


def _seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------------------------ main loop
def train_run(
    run_id: str,
    model_spec: dict,
    opt_spec: dict,
    train: tuple,
    val: tuple,
    test: tuple,
    *,
    ckpt_dir: str,
    runs_dir: str = "results/runs",
    cfg: TrainConfig = None,
    seed: int = 42,
    augment: bool = True,
    final_test: bool = False,
    member: str = "Mahmoud Atef Mohamed",
    device=None,
    extra_config: dict = None,
    post_build=None,
    max_session_steps: int = None,
    benchmark_steps: int = None,
    force: bool = False,
) -> dict:
    """Train one run to completion (or resume it) and return its record dict.

    train/val/test: (x, y) tensors already on `device`. uint8 images are augmented when `augment`;
    float tensors (cached codes) should use augment=False.
    final_test: evaluate the selected checkpoint on TEST once. Leave False for hyper-parameter trials.
    max_session_steps: stop this session after N steps (state saved, status stays 'running').
    benchmark_steps: timing run only - no checkpoints, status 'benchmark', record gets s_per_step.
    """
    cfg = cfg or TrainConfig()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = cfg.amp and device.type == "cuda"
    run_dir = os.path.join(ckpt_dir, run_id)
    last_path, best_path = os.path.join(run_dir, "last.pt"), os.path.join(run_dir, "best.pt")

    rec = RunRecord(run_id, runs_dir)
    if rec["status"] == "completed" and os.path.exists(best_path) and not force and not benchmark_steps:
        print(f"[{run_id}] already completed - skipping")
        return rec.data

    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    config = {
        "model": model_spec, "optimizer": opt_spec, "train_cfg": asdict(cfg), "augment": augment,
        "n_train": int(len(train[0])), "n_val": int(len(val[0])), "n_test": int(len(test[0])),
        **(extra_config or {}),
    }
    rec.update(member=member, commit_hash=get_git_hash(), config=config, seed=seed, gpu=gpu,
               status="benchmark" if benchmark_steps else "running", failure_notes="")
    rec.save()

    try:
        _seed_all(seed)
        model = build_model(model_spec, load_init=True)
        if post_build is not None:
            post_build(model)
        model.to(device)
        if cfg.channels_last and device.type == "cuda":
            model = model.to(memory_format=torch.channels_last)
        optimizer = build_optimizer(opt_spec, _param_groups(model))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, make_lr_lambda(cfg.max_steps, cfg.warmup_frac))
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
        batcher = StepBatcher(train[0], train[1], cfg.batch_size, seed=seed, augment=augment)

        step, best_f1, best_acc_at_best, best_step, bad_evals = 0, -1.0, 0.0, 0, 0
        val_history = []
        skipped_total, consec_skips = 0, 0  # optimiser updates skipped by the GradScaler (fp16 overflow)
        if not benchmark_steps and os.path.exists(last_path):
            st = torch.load(last_path, map_location=device, weights_only=False)
            model.load_state_dict(st["model_state_dict"])
            optimizer.load_state_dict(st["optimizer_state_dict"])
            scheduler.load_state_dict(st["scheduler_state_dict"])
            scaler.load_state_dict(st["scaler_state_dict"])
            batcher.load_state_dict(st["batcher"])
            _set_rng_state(st["rng"])
            step, best_f1, best_step, bad_evals = st["step"], st["best_f1"], st["best_step"], st["bad_evals"]
            best_acc_at_best, val_history = st["best_acc_at_best"], st["val_history"]
            skipped_total = st.get("skipped_total", 0)
            if os.path.exists(best_path):  # best.pt can be ahead of last.pt
                bm = torch.load(best_path, map_location="cpu", weights_only=False)
                if bm["val_macro_f1"] > best_f1:
                    best_f1, best_step, best_acc_at_best = bm["val_macro_f1"], bm["step"], bm["val_acc"]
            print(f"[{run_id}] resumed at step {step}")

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        stop_at = benchmark_steps or cfg.max_steps
        session_start = time.time()
        mark = session_start
        session_steps = 0
        loss_sum, loss_n, diverged = torch.zeros((), device=device), 0, False
        evals_done = len(val_history)

        def flush_time():
            nonlocal mark
            now = time.time()
            rec.add_time(now - mark)
            mark = now
            if device.type == "cuda":
                rec.note_peak_mb(torch.cuda.max_memory_allocated() / (1024 ** 2))

        def save_last():
            if benchmark_steps:
                return
            _atomic_save({
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(), "scaler_state_dict": scaler.state_dict(),
                "step": step, "rng": _get_rng_state(), "batcher": batcher.state_dict(),
                "best_f1": best_f1, "best_step": best_step, "best_acc_at_best": best_acc_at_best,
                "bad_evals": bad_evals, "val_history": val_history, "spec": model_spec,
                "skipped_total": skipped_total,
            }, last_path)

        while step < stop_at:
            model.train()
            xb, yb = batcher.next_batch()
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            if cfg.channels_last and xb.dim() == 4 and device.type == "cuda":
                xb = xb.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(model(xb).float(), yb)
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scale_before = scaler.get_scale()  # a disabled scaler always reports 1.0
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale_before:
                # fp16 overflow: GradScaler skipped optimizer.step(). Not an update -> do not advance the
                # LR schedule or the step budget (this is what the "lr_scheduler.step() before
                # optimizer.step()" warning was about). max_steps therefore counts APPLIED updates.
                skipped_total += 1
                consec_skips += 1
                if consec_skips > MAX_CONSECUTIVE_SKIPS:
                    diverged = True
                    rec.update(failure_notes=f"{consec_skips} consecutive fp16-overflow skipped updates at step {step} (diverged)")
                    break
                continue
            consec_skips = 0
            scheduler.step()
            step += 1
            session_steps += 1
            loss_sum += loss.detach().float()
            loss_n += 1

            if step % cfg.eval_every == 0 or step == cfg.max_steps:
                train_loss = float(loss_sum) / max(loss_n, 1)
                loss_sum, loss_n = torch.zeros((), device=device), 0
                if not math.isfinite(train_loss):
                    diverged = True
                    rec.update(failure_notes=f"non-finite training loss at step {step} (diverged)")
                    break
                m = evaluate_model(model, val[0], val[1], device, amp=use_amp, n_classes=cfg.n_classes)
                val_history.append({"step": step, "val_acc": round(m["top1"], 4),
                                    "val_macro_f1": round(m["macro_f1"], 6),
                                    "val_loss": round(m["loss"], 5), "train_loss": round(train_loss, 5)})
                evals_done += 1
                if m["macro_f1"] > best_f1:
                    best_f1, best_step, best_acc_at_best, bad_evals = m["macro_f1"], step, m["top1"], 0
                    if not benchmark_steps:
                        _atomic_save({"model_state_dict": model.state_dict(), "spec": model_spec, "step": step,
                                      "val_acc": m["top1"], "val_macro_f1": m["macro_f1"], "seed": seed,
                                      "run_id": run_id}, best_path)
                else:
                    bad_evals += 1
                flush_time()
                rec.update(skipped_updates=skipped_total, val_history=val_history, best_val_macro_f1=round(max(best_f1, 0.0), 6),
                           best_val_acc=round(max(h["val_acc"] for h in val_history), 4))
                if evals_done % cfg.ckpt_every_evals == 0:
                    save_last()
                rec.save()
                if bad_evals >= cfg.patience:
                    print(f"[{run_id}] early stop at step {step} (best step {best_step})")
                    break
            if max_session_steps is not None and session_steps >= max_session_steps and step < stop_at:
                flush_time()
                save_last()
                rec.save()
                print(f"[{run_id}] session cut at step {step}; resume by calling train_run again")
                return rec.data

        flush_time()

        if benchmark_steps:
            sps = (time.time() - session_start) / max(session_steps, 1)
            total, trainable = count_params(model)
            rec.update(status="benchmark", params=total, params_trainable=trainable, s_per_step=round(sps, 5),
                       projected_min_for_max_steps=round(sps * cfg.max_steps / 60.0, 4))
            rec.save()
            print(f"[{run_id}] BENCHMARK {sps:.3f} s/step -> {sps * cfg.max_steps / 60:.1f} min for {cfg.max_steps} "
                  f"steps, peak {rec['peak_gpu_mb']:.0f} MB")
            return rec.data

        if not os.path.exists(best_path):  # diverged before the first eval
            m = evaluate_model(model, val[0], val[1], device, amp=False, n_classes=cfg.n_classes)
            best_f1, best_step, best_acc_at_best = m["macro_f1"], step, m["top1"]
            _atomic_save({"model_state_dict": model.state_dict(), "spec": model_spec, "step": step,
                          "val_acc": m["top1"], "val_macro_f1": m["macro_f1"], "seed": seed, "run_id": run_id}, best_path)

        # ---- final: reload the selected checkpoint, re-score VAL, optionally TEST (once) ----
        best = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best["model_state_dict"])
        mv = evaluate_model(model, val[0], val[1], device, amp=False, n_classes=cfg.n_classes)
        total, trainable = count_params(model)
        update = dict(
            status="diverged" if diverged else "completed", skipped_updates=skipped_total,
            params=total, params_trainable=trainable,
            selected_step=int(best["step"]), selected_val_acc=round(mv["top1"], 4),
            best_val_macro_f1=round(mv["macro_f1"], 6), val_top5=round(mv["top5"], 4),
            best_val_acc=round(max(h["val_acc"] for h in val_history), 4) if val_history else round(mv["top1"], 4),
            steps_run=step, early_stopped=bool(step < cfg.max_steps and not diverged),
            steps_to_90pct_val_acc=steps_to_fraction(val_history, 0.9),
            test_evaluated=False,
        )
        if final_test:
            mt = evaluate_model(model, test[0], test[1], device, amp=False, n_classes=cfg.n_classes)
            update.update(test_acc=round(mt["top1"], 4), test_macro_f1=round(mt["macro_f1"], 6),
                          test_top5=round(mt["top5"], 4), test_cm=mt["cm"], test_evaluated=True)
        rec.update(**update)
        rec.save()
        print(f"[{run_id}] {rec['status']}: val_acc={mv['top1']:.2f} val_f1={mv['macro_f1']:.4f}"
              + (f" test_acc={rec['test_acc']:.2f} test_f1={rec['test_macro_f1']:.4f}" if final_test else "")
              + f" steps={step} time={rec['total_train_time_sec']:.0f}s")
        return rec.data

    except Exception:
        rec.update(status="failed", failure_notes=traceback.format_exc()[-2000:])
        rec.save()
        raise
