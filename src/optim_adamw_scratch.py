"""AdamW written from scratch (Loshchilov & Hutter, decoupled weight decay), for the optimiser study.

It subclasses only the bare `torch.optim.Optimizer` container (param groups, state, state_dict); the
update rule itself is written out here and does not call torch.optim.AdamW. tests/test_adamw.py checks
it against torch.optim.AdamW step by step.

For every parameter p with gradient g, per group (lr, beta1, beta2, eps, weight_decay), step t = 1, 2, ...:

    p      <- p * (1 - lr * weight_decay)                    # decoupled decay: NOT added to g
    m      <- beta1 * m + (1 - beta1) * g
    v      <- beta2 * v + (1 - beta2) * g^2
    m_hat  <- m / (1 - beta1^t)
    v_hat  <- v / (1 - beta2^t)
    p      <- p - lr * m_hat / (sqrt(v_hat) + eps)

(torch evaluates the last line as  p - (lr / (1 - beta1^t)) * m / (sqrt(v) / sqrt(1 - beta2^t) + eps);
the two are algebraically identical, and this file uses torch's grouping so float32 results agree to
rounding error.)
"""
import math

import torch
from torch.optim import Optimizer


class AdamWScratch(Optimizer):
    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 1e-2):
        if lr < 0.0 or eps < 0.0 or weight_decay < 0.0:
            raise ValueError("lr, eps and weight_decay must be >= 0")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError("betas must be in [0, 1)")
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (beta1, beta2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("AdamWScratch does not support sparse gradients")
                g = p.grad
                st = self.state[p]
                if not st:  # lazy state init, same keys as torch.optim.AdamW
                    st["step"] = torch.tensor(0.0)
                    st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["step"] += 1
                t = float(st["step"])
                m, v = st["exp_avg"], st["exp_avg_sq"]

                p.mul_(1.0 - lr * wd)                       # decoupled weight decay
                m.mul_(beta1).add_(g, alpha=1.0 - beta1)    # first moment
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)  # second moment
                bc1 = 1.0 - beta1 ** t
                bc2 = 1.0 - beta2 ** t
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                p.addcdiv_(m, denom, value=-lr / bc1)
        return loss
