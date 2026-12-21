import numpy as np
import torch

from src.data import StepBatcher, concat_synthetic, iter_eval, load_t40, make_generator, random_crop_flip


def _candidates(img, pad=4):
    """All 81 crops x 2 flips of one padded [C,H,W] image."""
    C, H, W = img.shape
    p = torch.zeros(C, H + 2 * pad, W + 2 * pad, dtype=img.dtype)
    p[:, pad:pad + H, pad:pad + W] = img
    out = []
    for oy in range(2 * pad + 1):
        for ox in range(2 * pad + 1):
            crop = p[:, oy:oy + H, ox:ox + W]
            out += [crop, crop.flip(-1)]
    return out


def test_aug_shape_dtype_and_valid_crops():
    g = make_generator(0, "cpu")
    x = torch.randint(0, 256, (8, 3, 64, 64), dtype=torch.uint8)
    out = random_crop_flip(x, g)
    assert out.shape == x.shape and out.dtype == torch.uint8
    for i in range(8):  # every output is exactly some crop(+flip) of its own input
        assert any(torch.equal(out[i], c) for c in _candidates(x[i]))


def test_aug_offsets_and_flips_are_independent_per_image():
    g = make_generator(1, "cpu")
    img = torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8)
    out = random_crop_flip(img.repeat(256, 1, 1, 1), g)  # identical inputs
    distinct = {o.numpy().tobytes() for o in out}
    assert len(distinct) > 40  # shared offsets/flip would give exactly 1
    flipped = [any(torch.equal(o, c) for c in _candidates(img[0])[1::2]) for o in out]
    assert 0.3 < np.mean(flipped) < 0.7  # roughly half the images flipped


def test_aug_is_reproducible_from_generator_state():
    x = torch.randint(0, 256, (16, 3, 64, 64), dtype=torch.uint8)
    g = make_generator(5, "cpu")
    random_crop_flip(x, g)
    state = g.get_state()
    a = random_crop_flip(x, g)
    g2 = make_generator(0, "cpu")
    g2.set_state(state)
    assert torch.equal(a, random_crop_flip(x, g2))


def test_batcher_drop_last_covers_each_sample_once_per_epoch():
    n, bs = 100, 16
    y = torch.arange(n)
    b = StepBatcher(torch.zeros(n, 3, 64, 64, dtype=torch.uint8), y, batch_size=bs, seed=0, augment=False)
    seen = []
    for _ in range(n // bs):  # 6 full batches = one epoch
        xb, yb = b.next_batch()
        assert xb.shape[0] == bs and xb.dtype == torch.float32 and xb.max() <= 1.0
        seen += yb.tolist()
    assert len(set(seen)) == (n // bs) * bs  # no repeats within an epoch
    b.next_batch()
    assert b.epoch == 2


def test_batcher_state_roundtrip_continues_same_stream():
    x = torch.randint(0, 256, (64, 3, 64, 64), dtype=torch.uint8)
    y = torch.arange(64)
    a = StepBatcher(x, y, batch_size=16, seed=3)
    for _ in range(3):
        a.next_batch()
    state = a.state_dict()
    rest_a = [a.next_batch() for _ in range(6)]  # crosses an epoch boundary
    b = StepBatcher(x, y, batch_size=16, seed=999)  # different seed: state must override it
    b.load_state_dict(state)
    rest_b = [b.next_batch() for _ in range(6)]
    for (xa, ya), (xb, yb) in zip(rest_a, rest_b):
        assert torch.equal(xa, xb) and torch.equal(ya, yb)


def test_codes_batcher_has_no_augmentation_and_keeps_floats():
    z = torch.randn(40, 128)
    b = StepBatcher(z, torch.zeros(40, dtype=torch.long), batch_size=8, augment=False)
    xb, _ = b.next_batch()
    assert xb.shape == (8, 128) and xb.dtype == torch.float32


def test_iter_eval_is_ordered_unaugmented_unit_range():
    x = torch.randint(0, 256, (7, 3, 64, 64), dtype=torch.uint8)
    out = torch.cat([xb for xb, _ in iter_eval(x, torch.zeros(7, dtype=torch.long), batch_size=3)])
    assert torch.allclose(out, x.float() / 255.0)


def test_load_t40_and_label_budgets(fake_npz):
    d = load_t40(fake_npz)
    assert d.train_x.shape == (200, 3, 64, 64) and d.train_x.dtype == torch.uint8
    assert d.val_x.shape[0] == 100 and d.test_x.shape[0] == 50
    x10, y10 = d.train_subset(10)
    assert len(x10) == 20 and torch.bincount(y10).tolist() == [2] * 10
    assert len(d.train_subset(100)[0]) == 200


def test_concat_synthetic_quantises_to_uint8():
    xr, yr = torch.zeros(4, 3, 64, 64, dtype=torch.uint8), torch.zeros(4, dtype=torch.long)
    xs, ys = torch.rand(6, 3, 64, 64), torch.ones(6, dtype=torch.long)
    x, y = concat_synthetic(xr, yr, xs, ys)
    assert x.dtype == torch.uint8 and len(x) == 10 and y.tolist() == [0] * 4 + [1] * 6
