"""Data loading and GPU-side batching/augmentation for Milestone 2.

Images are held as uint8 NCHW tensors (on the GPU on Colab). Augmentation (RandomCrop(64, padding=4)
+ RandomHorizontalFlip(0.5)) is applied per image with independent offsets and flip flags, using a
tracked torch.Generator whose state is saved in checkpoints, so a resumed run continues the exact
same batch order and augmentation stream.

Only TRAIN batches are augmented. VAL/TEST go through `iter_eval` untouched.
"""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class T40Data:
    train_x: torch.Tensor  # uint8 [N,3,64,64]
    train_y: torch.Tensor  # int64 [N]
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    train_10pct_idx: np.ndarray
    mean: np.ndarray  # TRAIN channel mean in [0, 1]
    std: np.ndarray  # TRAIN channel std in [0, 1]

    def train_subset(self, label_pct: int):
        """(x, y) of the labelled TRAIN set: all of TRAIN, or the fixed 10% stratified subset."""
        if label_pct == 100:
            return self.train_x, self.train_y
        if label_pct == 10:
            idx = torch.as_tensor(self.train_10pct_idx, dtype=torch.long, device=self.train_x.device)
            return self.train_x[idx], self.train_y[idx]
        raise ValueError(f"label_pct must be 10 or 100, got {label_pct}")


def _to_nchw(a: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().to(device)


def load_t40(npz_path: str, device="cpu") -> T40Data:
    """Load t40_dataset.npz into memory once (uint8, no normalisation)."""
    d = np.load(npz_path)
    return T40Data(
        train_x=_to_nchw(d["X_train"], device),
        train_y=torch.from_numpy(d["y_train"]).long().to(device),
        val_x=_to_nchw(d["X_val"], device),
        val_y=torch.from_numpy(d["y_val"]).long().to(device),
        test_x=_to_nchw(d["X_test"], device),
        test_y=torch.from_numpy(d["y_test"]).long().to(device),
        train_10pct_idx=d["train_10pct_idx"].astype(np.int64),
        mean=d["train_mean"].astype(np.float32),
        std=d["train_std"].astype(np.float32),
    )


def make_generator(seed: int, device) -> torch.Generator:
    g = torch.Generator(device=torch.device(device))
    g.manual_seed(int(seed))
    return g


def random_crop_flip(x: torch.Tensor, gen: torch.Generator, padding: int = 4, flip_p: float = 0.5) -> torch.Tensor:
    """RandomCrop(H, padding) + RandomHorizontalFlip(flip_p), independent per image.

    x: [B,C,H,W] (uint8 or float). Zero padding, like torchvision's default.
    Every image draws its own (offset_y, offset_x) in [0, 2*padding] and its own flip flag.
    """
    B, C, H, W = x.shape
    dev = x.device
    xp = x.new_zeros(B, C, H + 2 * padding, W + 2 * padding)
    xp[:, :, padding:padding + H, padding:padding + W] = x
    oy = torch.randint(0, 2 * padding + 1, (B,), generator=gen, device=dev)
    ox = torch.randint(0, 2 * padding + 1, (B,), generator=gen, device=dev)
    flip = torch.rand(B, generator=gen, device=dev) < flip_p
    ar_h = torch.arange(H, device=dev)
    ar_w = torch.arange(W, device=dev)
    iy = oy[:, None] + ar_h[None, :]
    ix_plain = ox[:, None] + ar_w[None, :]
    ix_flip = ox[:, None] + (W - 1 - ar_w)[None, :]
    ix = torch.where(flip[:, None], ix_flip, ix_plain)
    b = torch.arange(B, device=dev)[:, None, None, None]
    c = torch.arange(C, device=dev)[None, :, None, None]
    return xp[b, c, iy[:, None, :, None], ix[:, None, None, :]]


class StepBatcher:
    """Endless shuffled mini-batches with drop_last, driven by an optimiser-step budget.

    x: uint8 images [N,3,H,W] (augmentable) or float tensors such as cached latent codes
       (use augment=False). Yields float images in [0, 1] for uint8 input.
    """

    def __init__(self, x: torch.Tensor, y: torch.Tensor, batch_size: int = 128, seed: int = 0, augment: bool = True):
        if len(x) < batch_size:
            raise ValueError(f"need at least batch_size={batch_size} samples, got {len(x)}")
        self.x, self.y = x, y
        self.batch_size = batch_size
        self.augment = augment
        self.gen = make_generator(seed, x.device)
        self.perm = None
        self.ptr = 0
        self.epoch = 0

    def _new_epoch(self):
        self.perm = torch.randperm(len(self.x), generator=self.gen, device=self.x.device)
        self.ptr = 0
        self.epoch += 1

    def next_batch(self):
        if self.perm is None or self.ptr + self.batch_size > len(self.perm):
            self._new_epoch()
        b = self.perm[self.ptr:self.ptr + self.batch_size]
        self.ptr += self.batch_size
        xb, yb = self.x[b], self.y[b]
        if self.augment:
            xb = random_crop_flip(xb, self.gen)
        if xb.dtype == torch.uint8:
            xb = xb.float() / 255.0
        return xb, yb

    def state_dict(self) -> dict:
        return {"gen": self.gen.get_state(), "perm": self.perm, "ptr": self.ptr, "epoch": self.epoch}

    def load_state_dict(self, s: dict):
        self.gen.set_state(s["gen"].cpu())
        self.perm = None if s["perm"] is None else s["perm"].to(self.x.device)
        self.ptr = int(s["ptr"])
        self.epoch = int(s["epoch"])


def iter_eval(x: torch.Tensor, y: torch.Tensor, batch_size: int = 500):
    """Un-augmented, ordered batches. uint8 images are scaled to [0, 1]."""
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size]
        if xb.dtype == torch.uint8:
            xb = xb.float() / 255.0
        yield xb, y[i:i + batch_size]


def concat_synthetic(x_real: torch.Tensor, y_real: torch.Tensor, x_syn: torch.Tensor, y_syn: torch.Tensor):
    """Append generated images to a labelled TRAIN set (Step 5).

    x_syn is float in [0, 1] (decoder output) or uint8; it is quantised to uint8 so synthetic and
    real images share one storage format and the same augmentation path.
    """
    if x_syn.dtype != torch.uint8:
        x_syn = (x_syn.clamp(0, 1) * 255.0).round().to(torch.uint8)
    x_syn = x_syn.to(x_real.device)
    y_syn = y_syn.to(y_real.device)
    return torch.cat([x_real, x_syn], dim=0), torch.cat([y_real, y_syn], dim=0)
