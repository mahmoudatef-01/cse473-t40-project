# VAE-GAN and generated images as training data (Milestone 2, Steps 4 and 5)

Reference: the Milestone 2 slides (the team's decision, 2026-12-28). All training runs on Google Colab (T4).

## Goal
Answer two questions with recorded runs: does a discriminator improve the images of the M1 VAE, and do
generated images help a classifier that only has 10 % of the labels?

## Approaches considered
- **A (chosen): warm-start the M1 VAE and add a discriminator.** Same encoder and decoder as
  `vae_run3_z128`, so a difference comes from the adversarial training, not from a bigger network.
- **B: the larger residual encoder/decoder in `src/vaegan.py`, from scratch.** May give sharper images, but
  the comparison with the M1 VAE would mix two changes. Its `Discriminator` is reused in A.

## Step 4
- Discriminator: four 4x4 stride-2 convolutions (64-128-256-512) and one output, random initialisation.
- Encoder and decoder: `L = rec + beta*KL + lambda_adv*adv + lambda_fm*fm`. `rec` is the squared error summed
  over the image and `KL` is summed over the latent dimensions, as in M1. No pretrained network in any loss.
- Discriminator: BCE on real images, reconstructions and N(0, I) samples.
- Stabilisers: spectral norm, real label 0.9, discriminator learning rate 4x higher, linear ramp of the
  adversarial weights, feature matching.
- Runs: one without stabilisers, then lambda_adv = 10, 30, 100. Same seed and step budget.
- Choice: lowest FID against TRAIN, provided VAL reconstruction MSE is at most 1.5x that of the M1 VAE.
  TEST is never used.
- Comparison: FID with 5,000 images, classifier agreement, reconstructions of the same VAL images, copy check.

## Step 5
- Generator: whichever of the two has the lower FID in Table 2.3.
- One diagonal Gaussian per class, fitted on the codes of the labelled 10 % only (117 per class).
- ResNet18-64 with the locked AdamW setting, ratio 0 and 1, seeds 42-44: six runs.
- A difference is real only if it exceeds the larger of the two standard deviations.

## Not included
KID, ratios 0.25 and 0.5, the 100 % setting, and the fine-tuned encoder: the slides do not ask for them.
