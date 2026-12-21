import os
import tempfile
import numpy as np
from PIL import Image
from src.build_dataset import T40_CLASSES, build_dataset


def _create_synthetic_imagenet(root_dir: str):
    """Creates a tiny synthetic ImageNet directory (including Grayscale & CMYK) to test determinism."""
    train_dir = os.path.join(root_dir, "train")
    val_dir = os.path.join(root_dir, "val")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    val_csv = os.path.join(root_dir, "LOC_val_solution.csv")

    rng = np.random.default_rng(123)
    with open(val_csv, "w", encoding="utf-8") as f:
        f.write("ImageId,PredictionString\n")
        for label, (wnid, _) in T40_CLASSES.items():
            cls_dir = os.path.join(train_dir, wnid)
            os.makedirs(cls_dir, exist_ok=True)
            # Create 10 training images per class (8 RGB, 1 Grayscale L, 1 CMYK)
            for i in range(10):
                if i == 8:
                    arr = rng.integers(0, 256, size=(80, 90), dtype=np.uint8)
                    img = Image.fromarray(arr, mode="L")
                elif i == 9:
                    arr = rng.integers(0, 256, size=(70, 70, 4), dtype=np.uint8)
                    img = Image.fromarray(arr, mode="CMYK")
                else:
                    arr = rng.integers(0, 256, size=(85, 75, 3), dtype=np.uint8)
                    img = Image.fromarray(arr, mode="RGB")
                img.save(os.path.join(cls_dir, f"{wnid}_{i:03d}.JPEG"))

            # Create 2 validation (TEST) images per class
            for j in range(2):
                img_id = f"ILSVRC2012_val_{label:02d}_{j:03d}"
                arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
                Image.fromarray(arr, mode="RGB").save(os.path.join(val_dir, f"{img_id}.JPEG"))
                f.write(f"{img_id},{wnid} 0 0 64 64\n")

    return train_dir, val_dir, val_csv


def test_dataset_builder_determinism_and_splits():
    with tempfile.TemporaryDirectory() as tmp:
        train_dir, val_dir, val_csv = _create_synthetic_imagenet(tmp)
        npz_1 = os.path.join(tmp, "run1.npz")
        npz_2 = os.path.join(tmp, "run2.npz")

        build_dataset(train_dir, val_dir, val_csv, npz_1, os.path.join(tmp, "s1"), os.path.join(tmp, "r1"), seed=42)
        build_dataset(train_dir, val_dir, val_csv, npz_2, os.path.join(tmp, "s2"), os.path.join(tmp, "r2"), seed=42)

        # Context managers close the .npz handles, otherwise Windows cannot delete the temp dir.
        with np.load(npz_1) as d1, np.load(npz_2) as d2:
            # 1. Exact determinism across runs
            for key in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test", "train_10pct_idx", "train_mean", "train_std"]:
                assert np.array_equal(d1[key], d2[key]), f"Mismatch on {key} across identical runs"

            # 2. Exact shapes & split counts (10 classes * 9 train, 1 val, 2 test)
            assert d1["X_train"].shape == (90, 64, 64, 3)
            assert d1["X_val"].shape == (10, 64, 64, 3)
            assert d1["X_test"].shape == (20, 64, 64, 3)
            assert len(d1["train_10pct_idx"]) == 10  # 1 per class (10% of 9 rounded)
            assert set(d1["y_train"].tolist()) == set(range(10))


if __name__ == "__main__":
    test_dataset_builder_determinism_and_splits()
    print("ALL DATASET TESTS PASSED!")