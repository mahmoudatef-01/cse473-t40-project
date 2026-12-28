# CSE473 Computational Intelligence: Team T40

Learning ImageNet representations with variational autoencoders and GANs, on ten ILSVRC-2012 classes at 64×64.
Faculty of Engineering, Ain Shams University, Fall 2026.

| Label | WordNet ID | Class | Label | WordNet ID | Class |
|---|---|---|---|---|---|
| 0 | n01560419 | bulbul | 5 | n02840245 | binder |
| 1 | n01985128 | crayfish | 6 | n03379051 | football helmet |
| 2 | n02088238 | basset | 7 | n03657121 | lens cap |
| 3 | n02088364 | beagle | 8 | n04486054 | triumphal arch |
| 4 | n02486261 | patas | 9 | n12620546 | hip |

## What is where

| Folder | Content |
|---|---|
| `src/` | dataset builder, models, training, evaluation, tables and figures |
| `tests/` | unit tests; they run on a CPU with small made-up data |
| `configs/` | study settings (`m2/*.yaml`), split index files (`splits/`), team members (`members.yaml`) |
| `results/` | predictions, one JSON per training run (`runs/`), tables, figures, `checkpoints.csv` |
| `notebooks/` | the Kaggle and Colab notebooks that ran the experiments |
| `report/` | the milestone reports |

Images and model weights are not in the repository. They are in the team's Google Drive folder `CSE473_T40`:
`t40_dataset.npz`, `checkpoints/` (Milestone 1) and `checkpoints_m2/` (Milestone 2).
`results/checkpoints.csv` lists every checkpoint with its SHA-256.

## Install and test

```bash
pip install torch torchvision numpy scikit-learn matplotlib pandas pyyaml pillow pytest torch-fidelity==0.3.0
python -m pytest -q
```

## Rebuild the dataset from the raw ImageNet files

Accept the ImageNet terms first, then run this where the raw files are, for example in a Kaggle notebook with the
competition data attached (`notebooks/01-build-t40-dataset.ipynb`):

```bash
python src/build_dataset.py \
  --train_dir /kaggle/input/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/train \
  --val_dir /kaggle/input/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/val \
  --val_solution_csv /kaggle/input/imagenet-object-localization-challenge/LOC_val_solution.csv \
  --out_npz data/t40_dataset.npz --seed 42
```

Every image is converted to RGB, cropped to its central square, and resized to 64×64 (bicubic). The result is TRAIN 11,700,
VAL 1,300 and TEST 500 images. The splits in `configs/splits/` are fixed.

Known limitation: the stored `train_mean` is 0.350 for all three channels. It was summed in float32, which stops growing at
2^24. Every classifier uses the same constants, so comparisons are fair, but they are not the true channel means.

## Reproduce a table

All tables are generated from the run records, without a GPU:

```bash
python -m src.build_tables        # results/tables/*.csv
python -m src.plot_m2             # curves and bar charts
python -m src.plot_architectures  # block diagrams
python -m src.plot_optimisers     # learning-rate sweep
```

To check one number of a table from its checkpoint:

```bash
python -m src.evaluate --checkpoint <drive>/checkpoints_m2/m2_adv_resnet18_t3/best.pt --split val \
  --npz <drive>/t40_dataset.npz --verify-sha results/checkpoints.csv
```

To check that the files on Drive are the models of the run records:

```bash
python -m src.check_checkpoints --ckpt-dir <drive>/checkpoints_m2 --runs <drive>/results/runs
```

## Milestone 2 notebooks (Google Colab, T4)

| Notebook | Step |
|---|---|
| `04_backfill.ipynb` | linear probe, Milestone 1 classifiers under the common protocol, pretrained reference |
| `05_classifiers.ipynb` | 1: three classifiers |
| `06_optimisers.ipynb` | 2: five optimisers |
| `07_m1_vae_gen.ipynb` | 3: images from the Milestone 1 decoder |
| `08_vaegan.ipynb` | checkpoint repair, 4: VAE-GAN, 5: generated images as training data |

## Contribution report

```bash
python -m src.git_contrib                       # whole history
python -m src.git_contrib --since-tag m1-final  # Milestone 2 only
```
