import argparse
import csv
import os
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False

# Team T40 Assigned Classes (Label ID -> (WordNet ID, Class Name))
T40_CLASSES = {
    0: ("n01560419", "bulbul"),
    1: ("n01985128", "crayfish"),
    2: ("n02088238", "basset"),
    3: ("n02088364", "beagle"),
    4: ("n02486261", "patas"),
    5: ("n02840245", "binder"),
    6: ("n03379051", "football helmet"),
    7: ("n03657121", "lens cap"),
    8: ("n04486054", "triumphal arch"),
    9: ("n12620546", "hip"),
}

WNID_TO_LABEL = {wnid: label for label, (wnid, _) in T40_CLASSES.items()}

# Record any offensive or manually rejected filenames here so rebuilds stay exact
EXCLUDED_FILES = set()


def preprocess_image(filepath: str, size: int = 64):
    """
    Deterministic preprocessing pipeline:
      1. Opens image and verifies integrity.
      2. Converts non-RGB modes (Grayscale 'L', 'CMYK', 'P', 'RGBA') to 3-channel RGB.
      3. Center-crops to a square (min(width, height)) to preserve aspect ratio.
      4. Resizes to 64x64 using Bicubic interpolation.
    Returns: (uint8_array_64x64x3, original_mode, error_reason)
    """
    try:
        with Image.open(filepath) as img:
            orig_mode = img.mode
            img.load()
            if orig_mode != "RGB":
                img = img.convert("RGB")

            w, h = img.size
            crop_dim = min(w, h)
            left = (w - crop_dim) // 2
            top = (h - crop_dim) // 2
            img = img.crop((left, top, left + crop_dim, top + crop_dim))
            img = img.resize((size, size), resample=Image.Resampling.BICUBIC)

            arr = np.asarray(img, dtype=np.uint8)
            if arr.shape != (size, size, 3):
                return None, orig_mode, f"unexpected_shape_{arr.shape}"
            return arr, orig_mode, None
    except Exception as exc:
        return None, "UNKNOWN", f"corrupted_or_unreadable:{type(exc).__name__}"


def parse_val_solution_csv(csv_path: str) -> dict:
    """Parses Kaggle's LOC_val_solution.csv -> {image_id: wordnet_id}."""
    mapping = {}
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row["ImageId"].strip()
            wnid = row["PredictionString"].strip().split()[0]
            mapping[img_id] = wnid
    return mapping


def build_dataset(
    train_dir: str,
    val_dir: str,
    val_solution_csv: str,
    out_npz: str,
    splits_dir: str = "configs/splits",
    results_dir: str = "results",
    seed: int = 42,
):
    os.makedirs(os.path.dirname(out_npz) or ".", exist_ok=True)
    os.makedirs(splits_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    rng = np.random.default_rng(seed)
    stats = {
        lbl: {
            "train": 0,
            "val": 0,
            "test": 0,
            "converted_non_rgb": 0,
            "mode_counts": Counter(),
            "rejected": [],
        }
        for lbl in T40_CLASSES
    }

    X_train_list, y_train_list, train_files = [], [], []
    X_val_list, y_val_list, val_files = [], [], []
    X_test_list, y_test_list, test_files = [], [], []

    # 1. Extract Team T40 TRAIN folders -> Stratified 90% TRAIN / 10% VAL per class
    for label, (wnid, class_name) in T40_CLASSES.items():
        class_folder = os.path.join(train_dir, wnid)
        if not os.path.isdir(class_folder):
            raise FileNotFoundError(f"Missing class folder: {class_folder}")

        valid_items = []
        for fname in sorted(os.listdir(class_folder)):
            if fname in EXCLUDED_FILES:
                stats[label]["rejected"].append((fname, "manually_excluded"))
                continue
            fpath = os.path.join(class_folder, fname)
            if not os.path.isfile(fpath):
                continue

            arr, mode, err = preprocess_image(fpath, size=64)
            if err is not None:
                stats[label]["rejected"].append((fname, err))
                continue

            stats[label]["mode_counts"][mode] += 1
            if mode != "RGB":
                stats[label]["converted_non_rgb"] += 1
            valid_items.append((fname, arr))

        n_total = len(valid_items)
        perm = rng.permutation(n_total)
        n_val = int(round(0.10 * n_total))
        val_indices = set(perm[:n_val].tolist())

        for idx, (fname, arr) in enumerate(valid_items):
            if idx in val_indices:
                X_val_list.append(arr)
                y_val_list.append(label)
                val_files.append((fname, label, wnid))
                stats[label]["val"] += 1
            else:
                X_train_list.append(arr)
                y_train_list.append(label)
                train_files.append((fname, label, wnid))
                stats[label]["train"] += 1

        print(f"[Class {label}: {wnid} ({class_name})] TRAIN={stats[label]['train']}, VAL={stats[label]['val']}")

    # 2. Extract Official ILSVRC-2012 Validation Images -> 500 TEST Images (50 per class)
    val_map = parse_val_solution_csv(val_solution_csv)
    for fname in sorted(os.listdir(val_dir)):
        img_id = os.path.splitext(fname)[0]
        wnid = val_map.get(img_id)
        if wnid not in WNID_TO_LABEL:
            continue

        label = WNID_TO_LABEL[wnid]
        if fname in EXCLUDED_FILES:
            stats[label]["rejected"].append((fname, "test_manually_excluded"))
            continue

        fpath = os.path.join(val_dir, fname)
        arr, mode, err = preprocess_image(fpath, size=64)
        if err is not None:
            stats[label]["rejected"].append((fname, f"test_{err}"))
            continue

        stats[label]["mode_counts"][mode] += 1
        if mode != "RGB":
            stats[label]["converted_non_rgb"] += 1

        X_test_list.append(arr)
        y_test_list.append(label)
        test_files.append((fname, label, wnid))
        stats[label]["test"] += 1

    X_train = np.stack(X_train_list, axis=0)
    y_train = np.array(y_train_list, dtype=np.int64)
    X_val = np.stack(X_val_list, axis=0)
    y_val = np.array(y_val_list, dtype=np.int64)
    X_test = np.stack(X_test_list, axis=0)
    y_test = np.array(y_test_list, dtype=np.int64)

    # 3. Fixed-seed class-stratified 10% subset of TRAIN for label-efficiency study
    train_10pct_indices = []
    for label in T40_CLASSES:
        cls_idx = np.where(y_train == label)[0]
        n_sub = max(1, int(round(0.10 * len(cls_idx))))
        chosen = rng.choice(cls_idx, size=n_sub, replace=False)
        train_10pct_indices.extend(sorted(chosen.tolist()))
    train_10pct_idx = np.array(sorted(train_10pct_indices), dtype=np.int64)

    # 4. Channel mean & std fitted strictly on TRAIN ONLY (scaled to [0, 1])
    train_float = X_train.astype(np.float32) / 255.0
    train_mean = train_float.mean(axis=(0, 1, 2))
    train_std = train_float.std(axis=(0, 1, 2))

    # 5. Save single packed dataset archive (< 200 MB) for Colab RAM loading
    np.savez(
        out_npz,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        train_10pct_idx=train_10pct_idx,
        train_mean=train_mean,
        train_std=train_std,
    )

    # 6. Save Git-tracked split index files
    for split_name, rows in [
        ("train_idx.csv", train_files),
        ("val_idx.csv", val_files),
        ("test_idx.csv", test_files),
    ]:
        with open(os.path.join(splits_dir, split_name), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "filename", "label", "wnid"])
            for i, (fn, lbl, wn) in enumerate(rows):
                writer.writerow([i, fn, lbl, wn])

    with open(os.path.join(splits_dir, "train_10pct_idx.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["train_index", "filename", "label", "wnid"])
        for idx in train_10pct_idx:
            fn, lbl, wn = train_files[idx]
            writer.writerow([int(idx), fn, lbl, wn])

    # 7. Save Table 1.1 CSV
    table_path = os.path.join(results_dir, "table_1_1_dataset.csv")
    with open(table_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Label", "WordNet_ID", "Class_Name",
            "TRAIN", "VAL", "TEST", "Total",
            "Converted_to_RGB", "Rejected_Count", "Notes"
        ])
        for label, (wnid, class_name) in T40_CLASSES.items():
            s = stats[label]
            tot = s["train"] + s["val"] + s["test"]
            non_rgb_detail = ", ".join(
                f"{m}:{c}" for m, c in sorted(s["mode_counts"].items()) if m != "RGB"
            ) or "None"
            rej_detail = "; ".join(f"{fn} ({r})" for fn, r in s["rejected"]) or "None"
            writer.writerow([
                label, wnid, class_name,
                s["train"], s["val"], s["test"], tot,
                s["converted_non_rgb"], len(s["rejected"]),
                f"Non-RGB: {non_rgb_detail} | Rejected: {rej_detail}"
            ])

    # 8. Save Figure 1: Sample preprocessed images for every class (10 rows x 5 cols)
    fig, axes = plt.subplots(10, 5, figsize=(10, 18))
    for label, (_, class_name) in T40_CLASSES.items():
        cls_imgs = X_train[y_train == label][:5]
        for col in range(5):
            ax = axes[label, col]
            ax.imshow(cls_imgs[col])
            ax.axis("off")
            if col == 0:
                ax.set_title(f"{label}: {class_name}", fontsize=9, loc="left", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig_1_class_samples.png"), dpi=150)
    plt.close(fig)

    print(f"\nSaved archive: {out_npz} ({os.path.getsize(out_npz) / (1024**2):.2f} MB)")
    print(f"Shapes -> TRAIN: {X_train.shape}, VAL: {X_val.shape}, TEST: {X_test.shape}")
    print(f"TRAIN 10% subset size: {len(train_10pct_idx)}")
    print(f"TRAIN channel mean: {train_mean.round(4)}, std: {train_std.round(4)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", required=True)
    parser.add_argument("--val_dir", required=True)
    parser.add_argument("--val_solution_csv", required=True)
    parser.add_argument("--out_npz", default="data/t40_dataset.npz")
    parser.add_argument("--splits_dir", default="configs/splits")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_dataset(
        args.train_dir,
        args.val_dir,
        args.val_solution_csv,
        args.out_npz,
        splits_dir=args.splits_dir,
        results_dir=args.results_dir,
        seed=args.seed,
    )