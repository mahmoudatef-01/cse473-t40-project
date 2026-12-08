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

