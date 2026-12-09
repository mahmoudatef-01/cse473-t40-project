\# CSE473: Computational Intelligence — Team T40



Learning ImageNet Representations with Variational Autoencoders and GANs on Team T40's 10 assigned ILSVRC-2012 classes.



\## Repository Structure

\* `src/` — Dataset builder, VAE, classifiers, evaluation scripts, and run logger

\* `tests/` — Unit tests for data shapes, determinism, and model forward passes

\* `configs/` — Hyperparameter configurations and deterministic split index files

\* `results/` — CSV tables, figures, `checkpoints.csv`, `predictions.md`, and `runs/\*.json`

\* `notebooks/` — Google Colab / Kaggle execution notebooks

\* `report/` — Final Milestone 1 and Milestone 2 PDF reports



\## Rebuilding the Dataset

\*(To be populated with the exact `src/build\_dataset.py` command in Phase 1.)\*



\## Reproducing Results

\*(To be populated with the exact evaluation command in Phase 4.)\*
## Rebuilding the Dataset

Team T40's 10 classes (`n01560419`, `n01985128`, `n02088238`, `n02088364`, `n02486261`, `n02840245`, `n03379051`, `n03657121`, `n04486054`, `n12620546`) are extracted deterministically (`seed=42`) from ILSVRC-2012:

\* \*\*Preprocessing:\*\* Non-RGB images (`L`, `CMYK`, `P`, `RGBA`) converted to 3-channel `RGB`, center-cropped to a square (`min(W, H)`), and resized to `64x64` via Bicubic interpolation.

\* \*\*Splits:\*\* Stratified 90% `TRAIN` / 10% `VAL` from training folders (`seed=42`), 500 official validation images as `TEST`, plus a fixed-seed stratified 10% subset of `TRAIN` (`configs/splits/train\_10pct\_idx.csv`).



```bash

python src/build\_dataset.py \\

&#x20; --train\_dir /kaggle/input/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/train \\

&#x20; --val\_dir /kaggle/input/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/val \\

&#x20; --val\_solution\_csv /kaggle/input/imagenet-object-localization-challenge/LOC\_val\_solution.csv \\

&#x20; --out\_npz data/t40\_dataset.npz \\

&#x20; --seed 42

# CSE473: Computational Intelligence — Team T40 Project

**Repository:** `https://github.com/mahmoudatef-01/cse473-t40-project`  
**Institution:** Faculty of Engineering, Ain Shams University (Fall 2026)  
**Team T40 Assigned Classes (10):** `bulbul` (`n01560419`), `crayfish` (`n01985128`), `basset` (`n02088238`), `beagle` (`n02088364`), `patas` (`n02486261`), `binder` (`n02840245`), `football helmet` (`n03379051`), `lens cap` (`n03657121`), `triumphal arch` (`n04486054`), `hip` (`n12620546`).

---

## Repository Structure
* `src/`: Deterministic dataset builder (`build_dataset.py`), Conv-VAE architecture & training (`vae.py`, `train_vae.py`), downstream classifiers (`classifier.py`, `train_classifier.py`), and JSON run logger (`run_logger.py`).
* `tests/`: Unit tests verifying dataset determinism (`test_dataset.py`), Conv-VAE shapes/KL (`test_vae.py`), and frozen/fine-tuned classifier gradients (`test_classifier.py`).
* `configs/splits/`: Immutable CSV split indices (`train_idx.csv`, `val_idx.csv`, `test_idx.csv`, `train_10pct_idx.csv`).
* `results/`: Pre-experiment predictions (`predictions.md`), SHA-256 model ledger (`checkpoints.csv`), Tables 1.1–1.3 (`*.csv`), Figures 1–6 (`*.png`), and per-run JSON logs (`results/runs/*.json`).
* `notebooks/`: Executed Kaggle and Google Colab notebooks (`01-build-t40-dataset.ipynb`, `02_train_conv_vae.ipynb`, `03_train_classifiers.ipynb`).
* `report/`: Milestone 1 LaTeX source (`milestone1_report.tex`) and compiled PDF (`milestone1_report.pdf`).

---

## External Storage (Google Drive)
Large binary artifacts are excluded from Git via `.gitignore` and hosted in the shared team folder `GoogleDrive/CSE473_T40/`:
* **Dataset Archive:** `CSE473_T40/t40_dataset.npz` (~158 MB, $64 \times 64 \times 3$ `uint8` arrays + `TRAIN`-only normalization stats).
* **Model Checkpoints:** `CSE473_T40/checkpoints/*.pt` (verified via SHA-256 digests in `results/checkpoints.csv`).

---

## Reproducing Milestone 1 (`seed=42`)

### 1. Run Unit Tests
```bash
python -m tests.test_dataset
python -m tests.test_vae
python -m tests.test_classifier
python src/build_dataset.py \
  --train_dir /kaggle/input/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/train \
  --val_dir /kaggle/input/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/val \
  --val_solution_csv /kaggle/input/imagenet-object-localization-challenge/LOC_val_solution.csv \
  --out_npz data/t40_dataset.npz \
  --seed 42
from src.train_vae import run_all_phase2_experiments
run_all_phase2_experiments(
    npz_path="/content/drive/MyDrive/CSE473_T40/t40_dataset.npz",
    checkpoints_dir="/content/drive/MyDrive/CSE473_T40/checkpoints",
    seed=42,
)

from src.train_classifier import run_all_phase3_experiments
run_all_phase3_experiments(
    npz_path="/content/drive/MyDrive/CSE473_T40/t40_dataset.npz",
    pretrained_vae_ckpt="/content/drive/MyDrive/CSE473_T40/checkpoints/vae_run3_z128_best.pt",
    checkpoints_dir="/content/drive/MyDrive/CSE473_T40/checkpoints",
    seed=42,
)