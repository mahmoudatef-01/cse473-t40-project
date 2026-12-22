# CLAUDE.md — CSE473 T40 project (Milestone 2)

Owner: Mahmoud Atef Mohamed Mahmoud (2001313), GitHub `mahmoudatef-01`, Team T40.
Brief: `docs_ref/Project Description - Fall 26.pdf` (text-extractable with pypdf). The TA slides in
`docs_ref/` are image-only. The rules below are the record; you don't need to re-read the PDFs.

## Workflow
- Local machine is Windows: code, tests, tables and the report are done here. GPU training runs on Colab (T4) with checkpoints on Drive.
- Work in small, verified phases. Plan first, then wait for the user's OK. After a Colab run, wait until the user drops the JSON into `results/runs/`.
- Commits: no `Co-Authored-By` trailer (the user's decision; AI use is disclosed in the report instead). Plain descriptive messages.
- Branch: `m2-dev` (from `main`). Never force-push. Never touch the tag `m1-final`. Merge PRs with a merge commit only. Tag `m2-final` at submission.
- Keep out of git: data, `*.npz`, `*.pt` checkpoints, and `docs_ref/`. Images are ignored except `results/**/*.png` and static report assets/logos under `report/**` (png/jpg/jpeg/pdf).
- Git identities: `Mahmoud Atef Mohamed <238755639+mahmoudatef-01@users.noreply.github.com>` (local/Colab) and `mahmoudatef-01` (GitHub merges). The contribution script must map both to one member.
- Before each main study, add a prediction to `results/predictions.md` (author "Mahmoud Atef") and commit it before running. Main studies: classifiers, optimisers, VAE vs VAE-GAN, synthetic augmentation. Write plain markdown there: the M1 file has escaped backslashes (`\#`, `\*`) that must be removed before the M2 predictions are added.
- `src/git_contrib.py` counts code lines (`.py .sh .yaml .yml .toml .cfg .ini`) separately from notebooks and other files (JSON, split CSVs, result CSVs). It reports commits, active days, +/- lines and main files per member, plus a weekly-commit chart. The exact command goes in the report.

## Data (immutable)
- 10 classes (label: wnid name): 0 n01560419 bulbul, 1 n01985128 crayfish, 2 n02088238 basset, 3 n02088364 beagle, 4 n02486261 patas, 5 n02840245 binder, 6 n03379051 football helmet, 7 n03657121 lens cap, 8 n04486054 triumphal arch, 9 n12620546 hip.
- Splits in `configs/splits/` are never regenerated: TRAIN 11,700 (1,170/class), VAL 1,300 (130/class), TEST 500 (50/class, official ILSVRC-2012 val). TRAIN-10% (`train_10pct_idx.csv`) is 1,170 images (117/class).
- `t40_dataset.npz` (on Drive) has keys `X_train,y_train,X_val,y_val,X_test,y_test` (uint8 NHWC 64x64x3), `train_10pct_idx`, `train_mean`, `train_std` (TRAIN-only channel stats in [0,1]). Load it into RAM once.
- Input scaling: models from scratch use `(x/255 - train_mean)/train_std`. Anything built on the M1 VAE encoder/decoder uses `x/255` in [0,1], because that is what it was trained on. The pretrained ResNet-18 reference uses ImageNet stats (mean `[0.485,0.456,0.406]`, std `[0.229,0.224,0.225]`); its shared 64x64 augmentation is applied first, then the image is upsampled bilinearly to 224x224.

## Split hygiene (never violate)
- Fit on TRAIN only: normalisation, models, probes, Gaussians.
- Decide on VAL only: selection, early stopping, HP choice. The metric is **VAL macro-F1**.
- TEST is evaluated once per final model and never drives a decision. VAL/TEST are never used for generation, Gaussian fitting or FID.

## Pretrained weights
- Allowed only for (1) the pretrained reference ResNet-18 (ImageNet-1k, input upsampled to 224x224, compared on **TEST only**) and (2) the Inception network inside FID/KID.
- Forbidden in the 3 advanced classifiers and the VAE-GAN: no VGG/perceptual loss and no LPIPS. Use discriminator feature matching instead.

## Classifier training protocol (identical for every image classifier)
Applies to the 3 advanced models, re-runs of the M1 fine-tuned encoder and supervised baseline, the pretrained reference, and every synthetic ratio.
- Augmentation (TRAIN only): `RandomCrop(64, padding=4)` + `RandomHorizontalFlip(0.5)`. None on VAL/TEST.
- Budget: `batch_size=128`, `drop_last=True`, **`max_steps=5460`** (= 60 x 91 full batches at 100%), whatever the training-set size. `max_steps` counts APPLIED optimiser updates: an fp16-overflow update skipped by the GradScaler advances neither the step counter nor the LR schedule (it is counted in `skipped_updates`; >200 in a row = diverged). Phase 1 runs (commit 77fd6c2) used the earlier behaviour, which let a few skipped updates advance the schedule.
- `channels_last` (NHWC) is a speed-only option stored in each run record; use one value for all Step 1 and Step 2 runs.
- Schedule: linear warm-up for 5% of `max_steps`, then cosine decay to 0 at `max_steps`.
- Eval every 91 steps on VAL. Early stopping: patience 15 evals on VAL macro-F1; keep the best-VAL-macro-F1 checkpoint.
- AMP fp16 (GradScaler). Checkpoint to Drive every eval with model + optimizer + scheduler + scaler + step + RNG states + best state + history, and resume cleanly.
- HP trials: **at most 4 per advanced classifier**, all at 100% labels, every trial reported. The chosen settings are reused unchanged at 10% and at every synthetic ratio.
- 10% runs: 3 seeds on the same subset, reported as mean ± std. A difference counts as real only if it exceeds `max(std_a, std_b)`.
- M1 `cls_finetune` and `cls_scratch` are re-run under this protocol (100% + 3-seed 10%) with the M1 model definitions unchanged (`src/classifier.py` `DownstreamClassifier`, `src/vae.py` `ConvVAE`). Only the training protocol changes; the report states this and why. New run_ids carry the prefix `m2p_` so the M1 JSONs are never overwritten.
- The first T4 run is benchmarked (s/step, peak MB) before any multi-run grid is launched.
- Report top-1 and macro-F1 on VAL & TEST, params, train time, peak GPU MB, and inference ms/img.

## Run records (`results/runs/<run_id>.json`, one file per run, failed/abandoned runs included)
Fields: `run_id, member, commit_hash, config, seed, gpu, total_train_time_sec` (accumulated across resumed sessions), `peak_gpu_mb, params, infer_ms_per_img, best_val_acc, best_val_macro_f1, test_acc, test_macro_f1, steps_to_90pct_val_acc, status` (running|completed|failed|abandoned), `failure_notes`.
- Each classifier JSON also stores `val_history`: a list of `{step, val_acc, val_macro_f1}`, one per eval. `src/build_tables.py` computes `steps_to_90pct_val_acc` from it: the first step reaching 90% of the reference best VAL acc. In Step 2 the reference is that optimiser's best VAL acc. The convention is stated in the report.
- Units: `*_acc` fields are percentages (0–100, as in the M1 JSONs); `*_macro_f1` are in [0, 1]. `best_val_macro_f1` is the selected checkpoint's score, `best_val_acc` the max VAL acc over evals, `selected_val_acc` the accuracy of the selected checkpoint. Statuses: running|completed|diverged|failed|abandoned|benchmark (build_tables ignores `benchmark`). TEST is filled only when `test_evaluated` is true; hyper-parameter trials are never TEST-evaluated by the trainer.
- Layout: Drive `checkpoints_m2/<run_id>/{last,best}.pt` (every checkpoint stores its model spec; `src/evaluate.py` rebuilds from it); `results/profiles/<model>.json` from `src/profiling.py` holds params and ms/img for Table 2.6 (M1 run JSONs stay frozen). Notebooks write runs/profiles/checkpoints.csv straight to Drive, then export a zip.
- Step 2 layout: `configs/m2/optimisers.yaml` (45 runs: 5 optimisers x (5 LRs + 2 stage-2 values) + 2 extra seeds each), run ids `m2_opt_<opt>_{lr1..lr5,s2a,s2b,best_s43,best_s44}`. `src/optim_study.py` locks stage 1 (best LR) and the best setting per optimiser in `results/optim_state/<opt>.json` (written once, never overwritten; rule: VAL macro-F1, then VAL acc, then fewer steps), then `results/selection_optimisers.json` names the ONE run allowed on TEST. Weight decay 0 for SGD/RMSprop/Adam/NAdam, AdamW (`adamw_scratch`) 0.01 outside its sweep; ResNet18-64 `t3` architecture unchanged, `channels_last` off. `src/verify_adamw.py` writes the AdamW-vs-torch verification table/figure.
- Tables 2.1–2.6 → `results/tables/*.csv`, generated only by `src/build_tables.py` from these JSONs. Figures go in `results/figures/`.
- M1 tables and figures at `results/` root are frozen. Do not redo them.
- `results/checkpoints.csv` holds Drive URL + SHA-256 for every model in a table. `src/evaluate.py --checkpoint <p> --split val|test` reproduces any number.

## M2 scope (summary)
1. Backfill: pretrained ResNet-18 reference; pure linear probe `nn.Linear(128,10)` on frozen `mu(x)` of `vae_run3_z128_best.pt` (100% & 10%); profiler for Table 2.6 (all M1+M2 models).
2. Advanced classifiers from scratch: ResNet18-64 (3x3 s1 stem, no maxpool), MobileNetV2-64, ViT-Small-64 (8x8 patches, dim 192, depth 6, DropPath + warm-up). Winner = best VAL macro-F1. Block diagrams + curves.
3. Optimisers on the winner: SGD-Nesterov (mom 0.9), RMSprop, Adam, AdamW, NAdam (library defaults named). 5 log-spaced LRs, then 2 values of one key param at the best LR (momentum: SGD/RMSprop; beta2: Adam/NAdam; weight_decay: AdamW), not crossed. That gives 35 runs, plus 2 extra seeds of each best setting (45 total). TEST once for the best seed of the best-mean setting. AdamW from scratch in `src/optim_adamw_scratch.py`, matched against torch with a pytest.
4. Generation with the M1 VAE: TRAIN `mu` only; global Gaussian (Cholesky + jitter) and per-class Gaussians (Ledoit-Wolf shrinkage). Figures: 64 N(0,I) vs 64 fitted samples; class grid; nearest-TRAIN copy check. FID/KID with `torch-fidelity` (pinned), 10k generated vs TRAIN. Classifier agreement.
5. VAE-GAN: E/Dec warm-started from `vae_run3_z128_best.pt`. D: 4-stage DCGAN with SpectralNorm and LeakyReLU(0.2), returns features + logits, trained with BCEWithLogits. Real label 0.9; D sees both `x_hat` and `G(z_prior)`. Losses: adversarial + pixel recon + KL + feature matching, all weights stated; TTUR. FID during training with ≥2,048 samples per point. Then refit Gaussians, compute FID/KID, agreement, VAL MSE, recon/interp comparisons, copy check, linear probe VAE vs VAE-GAN (Table 2.4). Failed/abandoned VAE-GAN runs also save their loss curves (G, D, recon) and sample grids to `results/figures/` and are cited by run_id in the failure-cases figure.
6. Synthetic augmentation: synthetic images come only from **Step 4's VAE-GAN decoder sampling its class-conditional Gaussians** fitted on VAE-GAN TRAIN `mu`. Never use the M1 VAE, and never VAL/TEST. Ratios 0/0.25/0.5/1 at 10% (+0/29/59/117 per class; class Gaussians fit only on the 117 labelled codes per class with Ledoit-Wolf/diagonal, since 117 < 128) and 100% (+0/293/585/1170). Models: optimiser-study best classifier and fine-tuned VAE encoder. 3 seeds at 10%. At 100%, ratio 0 is the 3-seed mean from Step 2.
7. Deliverables: tests (leakage, shapes, AdamW match, Gaussian NaN-free, evaluate smoke), git contribution table + weekly chart + command, `report/milestone2_report.pdf` (Summary, Data, Methods, Architectures, Protocol, Results starting from the predictions, Discussion, Contribution, AI-tool disclosure).
