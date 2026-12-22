"""Verification artefacts for the from-scratch AdamW (Table 2.2 companion + figure).

Trains the same small network from the same initialisation twice, once with torch.optim.AdamW and once
with AdamWScratch, on a fixed synthetic classification problem, with two parameter groups (decayed weights
and a no-decay group for biases), and records per step the loss of both and the largest absolute parameter
difference. Everything is CPU/float64 so the numbers are reproducible without a GPU.

    python -m src.verify_adamw [--steps 300] [--table results/tables/table_2_2_adamw_verification.csv]
                               [--figure results/figures/fig_2_2_adamw_verification.png]
"""
import argparse
import csv
import os

import torch

from src.optim_adamw_scratch import AdamWScratch


def _model(seed: int):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(20, 32), torch.nn.Tanh(), torch.nn.Linear(32, 5)).double()


def _groups(model, lr, wd):
    w = [p for p in model.parameters() if p.dim() > 1]
    b = [p for p in model.parameters() if p.dim() == 1]
    return [{"params": w, "lr": lr, "weight_decay": wd}, {"params": b, "lr": lr, "weight_decay": 0.0}]


def run(steps: int = 300, lr: float = 3e-3, wd: float = 0.05, betas=(0.9, 0.999), eps: float = 1e-8, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(256, 20, generator=g).double()
    y = (x[:, :5] @ torch.randn(5, 5, generator=g).double()).argmax(1)
    ref, mine = _model(seed), _model(seed)
    mine.load_state_dict(ref.state_dict())
    o_ref = torch.optim.AdamW(_groups(ref, lr, wd), lr=lr, betas=betas, eps=eps)
    o_mine = AdamWScratch(_groups(mine, lr, wd), lr=lr, betas=betas, eps=eps)
    rows = []
    for step in range(1, steps + 1):
        losses = []
        for m, o in ((ref, o_ref), (mine, o_mine)):
            o.zero_grad()
            loss = torch.nn.functional.cross_entropy(m(x), y)
            loss.backward()
            o.step()
            losses.append(float(loss.detach()))
        diff = max(float((a - b).detach().abs().max()) for a, b in zip(ref.parameters(), mine.parameters()))
        rows.append({"step": step, "loss_torch_adamw": losses[0], "loss_adamw_scratch": losses[1], "max_abs_param_diff": diff})
    return rows


def write_table(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_figure(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [r["step"] for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    a.plot(steps, [r["loss_torch_adamw"] for r in rows], lw=3, color="#9aa5b1", label="torch.optim.AdamW")
    a.plot(steps, [r["loss_adamw_scratch"] for r in rows], lw=1.2, ls="--", color="#c0392b", label="AdamWScratch")
    a.set_xlabel("step"); a.set_ylabel("training loss"); a.set_title("Same problem, same init"); a.legend()
    b.semilogy(steps, [max(r["max_abs_param_diff"], 1e-18) for r in rows], color="#2c5f8a")
    b.set_xlabel("step"); b.set_ylabel("max |parameter difference|"); b.set_title("Scratch vs torch (float64)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--table", default="results/tables/table_2_2_adamw_verification.csv")
    ap.add_argument("--figure", default="results/figures/fig_2_2_adamw_verification.png")
    a = ap.parse_args(argv)
    rows = run(a.steps)
    write_table(rows, a.table)
    write_figure(rows, a.figure)
    print(f"{a.steps} steps: max |param diff| over the run = {max(r['max_abs_param_diff'] for r in rows):.3e}; "
          f"final losses {rows[-1]['loss_torch_adamw']:.6f} vs {rows[-1]['loss_adamw_scratch']:.6f}")
    print("wrote", a.table, "and", a.figure)


if __name__ == "__main__":
    main()
