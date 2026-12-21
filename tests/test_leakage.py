"""Split hygiene on the committed index files (no images or torch needed)."""
import csv
import os
from collections import Counter

SPLITS = os.path.join(os.path.dirname(__file__), "..", "configs", "splits")


def _rows(name):
    with open(os.path.join(SPLITS, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_split_sizes_and_stratification():
    tr, va, te = _rows("train_idx.csv"), _rows("val_idx.csv"), _rows("test_idx.csv")
    assert (len(tr), len(va), len(te)) == (11700, 1300, 500)
    assert set(Counter(r["label"] for r in tr).values()) == {1170}
    assert set(Counter(r["label"] for r in va).values()) == {130}
    assert set(Counter(r["label"] for r in te).values()) == {50}


def test_splits_are_disjoint():
    names = {s: {r["filename"] for r in _rows(f"{s}_idx.csv")} for s in ("train", "val", "test")}
    assert len(names["train"]) == 11700 and len(names["val"]) == 1300 and len(names["test"]) == 500
    assert not names["train"] & names["val"]
    assert not names["train"] & names["test"]
    assert not names["val"] & names["test"]


def test_test_split_is_official_ilsvrc_validation():
    assert all(r["filename"].startswith("ILSVRC2012_val_") for r in _rows("test_idx.csv"))


def test_ten_percent_subset_is_inside_train_and_balanced():
    tr = _rows("train_idx.csv")
    sub = _rows("train_10pct_idx.csv")
    assert len(sub) == 1170
    assert set(Counter(r["label"] for r in sub).values()) == {117}
    for r in sub:  # index points at the same file/label in TRAIN
        t = tr[int(r["train_index"])]
        assert (t["filename"], t["label"]) == (r["filename"], r["label"])
    assert len({r["train_index"] for r in sub}) == 1170
