"""Block diagrams of the three classifiers, drawn from the real models.

    python -m src.plot_architectures [--out results/figures/fig_2_1_architectures.png]

Output sizes and parameter counts are read from the networks with forward hooks, so the diagram cannot
drift away from the code.
"""
import argparse
import os

import torch

from src.m2_config import load_classifier_config
from src.models.registry import build_model


def _size(t: torch.Tensor) -> str:
    s = tuple(t.shape[1:])
    return f"{s[1]}×{s[2]}×{s[0]}" if len(s) == 3 else "×".join(map(str, s))


def describe(model, stages: list) -> list:
    """[(label, output size, parameters)] for stages = [(label, [modules or parameters])].

    The size is the output of the last item, which must be a module."""
    outs = {}
    hooks = [mods[-1].register_forward_hook(lambda _m, _i, o, k=label: outs.__setitem__(k, o)) for label, mods in stages]
    with torch.no_grad():
        model.eval()(torch.zeros(1, 3, 64, 64))
    for h in hooks:
        h.remove()
    return [(label, _size(outs[label]), sum(p.numel() for m in mods for p in ([m] if isinstance(m, torch.nn.Parameter) else m.parameters()))) for label, mods in stages]


def resnet_stages(m) -> list:
    b = list(m.layers)
    return [("Stem\n3×3 conv", [m.stem])] + [(f"Stage {i + 1}\n2 residual\nblocks", b[2 * i:2 * i + 2]) for i in range(len(b) // 2)] \
        + [("Global\naverage pool", [m.pool]), ("Linear\n10 classes", [m.fc])]


def mobilenet_stages(m) -> list:
    """Consecutive inverted-residual blocks with the same output width form one stage."""
    f = list(m.features)
    groups = []
    for b in f[1:-1]:
        width = [c for c in b.modules() if isinstance(c, torch.nn.Conv2d)][-1].out_channels
        if groups and groups[-1][0] == width:
            groups[-1][1].append(b)
        else:
            groups.append((width, [b]))
    return [("Stem\n3×3 conv", [f[0]])] + [(f"{len(bs)} × MBConv\nwidth {w}", bs) for w, bs in groups] \
        + [("1×1 conv", [f[-1]]), ("Global\naverage pool", [m.pool]), ("Linear\n10 classes", [m.fc])]


def vit_stages(m) -> list:
    return [("Patches\n8×8 conv", [m.patch_embed]), ("+ class token\n+ position", [m.cls_token, m.pos_embed, m.pos_drop]),
            (f"{len(m.blocks)} encoder blocks\nattention + MLP\nwith skips", list(m.blocks)), ("LayerNorm", [m.norm]),
            ("Linear on the\nclass token", [m.head])]


STAGES = {"resnet18": ("ResNet18-64 (residual)", resnet_stages, "#2c5f8a"),
          "mobilenetv2": ("MobileNetV2-64 (efficient)", mobilenet_stages, "#2e8b57"),
          "vit": ("ViT-Small-64 (transformer)", vit_stages, "#c8501e")}


def draw(path: str, cfg_path: str = "configs/m2/classifiers.yaml") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = load_classifier_config(cfg_path)
    fig, axes = plt.subplots(3, 1, figsize=(15, 5.6))
    for ax, (fam, (title, stages, color)) in zip(axes, STAGES.items()):
        a = cfg["architectures"][fam]
        model = build_model({"name": a["model"], "kwargs": dict(a["arch"])}, load_init=False)
        boxes = [("Image", "64×64×3", None)] + describe(model, stages(model))
        w = 1.0 / len(boxes)
        for i, (label, size, n) in enumerate(boxes):
            x = (i + 0.5) * w
            ax.text(x, 0.58, label, ha="center", va="center", fontsize=9, transform=ax.transAxes,
                    bbox=dict(boxstyle="round,pad=0.45", fc="white" if n is None else color + "22", ec=color, lw=1.3))
            ax.text(x, 0.08, size + ("" if n is None else f"\n{n:,} params"), ha="center", va="center", fontsize=8, transform=ax.transAxes)
            if i:
                ax.text(i * w, 0.58, "→", ha="center", va="center", fontsize=13, color=color, transform=ax.transAxes)
        total = sum(p.numel() for p in model.parameters())
        ax.set_title(f"{title}: {total:,} parameters, all trained from scratch", loc="left", fontsize=11, fontweight="bold", color=color)
        ax.axis("off")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/figures/fig_2_1_architectures.png")
    print("wrote", draw(ap.parse_args().out))
