# Experiment Predictions - Team T40

> Rule: commit what you expect and why (with the author's name) BEFORE running each main study.

## 1. Milestone 1 - VAE Hyperparameter Settings (Runs 1-6)

- **Author:** Mahmoud Atef Mohamed
- **Prediction:** Increasing latent dimension will reduce reconstruction error up to a saturation point, while larger beta values will enforce stronger KL regularization and risk posterior collapse unless KL warm-up is turned on.

## 2. Milestone 1 - Classifiers and 10% Label Efficiency

- **Author:** Mahmoud Atef Mohamed
- **Prediction:** At 100% labels, end-to-end fine-tuning will match or slightly beat the supervised baseline, whereas at 10% labels the pretrained VAE encoder features will outperform training from random initialization.

### Phase 3 pre-experiment predictions (downstream classifiers and 10% label efficiency)

- **Logged by:** Mahmoud Atef Mohamed (`@mahmoudatef-01`)
- **Pretrained backbone:** `vae_run3_z128_best.pt` (d_z = 128, beta_max = 1.0, 128/128 active units)
- **Predictions:**
  1. **100% label budget (11,700 images):** End-to-end fine-tuning (`cls_finetune_100pct`) will achieve the highest Test Top-1 accuracy and Macro-F1 by adapting low-level convolutional filters to discriminative object features, outperforming the supervised baseline from scratch (`cls_scratch_100pct`) and the frozen linear/MLP probe (`cls_frozen_100pct`).
  2. **10% label efficiency (1,170 images):** Both pretrained regimes (`cls_finetune_10pct` and `cls_frozen_10pct`) will substantially outperform `cls_scratch_10pct`, because training a 4-layer CNN from random initialization on only 117 images per class will overfit quickly, whereas the VAE encoder already captures reusable edge, color, and shape representations from unlabeled images.
  3. **Class confusion:** Fine-grained canine breeds (`basset` vs. `beagle`) and visually complex outdoor categories (`patas`, `bulbul`) will show the highest off-diagonal confusion in Figure 6, whereas structurally distinct classes (`triumphal arch`, `football helmet`) will achieve the highest per-class recall.

## 3. Milestone 2 - Protocol Re-runs and Three Advanced Classifiers

- **Author:** Mahmoud Atef
- **Prediction:**
  - With augmentation and the 5460-step budget, the re-run fine-tuned encoder and supervised baseline gain 3-6 points of VAL macro-F1 over their M1 numbers, and still finish within about 1 point of each other at 100% labels.
  - ResNet18-64 gets the highest VAL macro-F1 (about 0.75-0.80), then MobileNetV2-64 (about 0.70), and ViT-Small-64 is lowest (about 0.55-0.65). A ViT has weak built-in assumptions about images, and 11,700 images are not enough to make up for that.
  - All three beat the M1-architecture classifiers. The pretrained ResNet-18 reference is highest on TEST (85% or more).

## 4. Milestone 2 - Optimiser Study

- **Author:** Mahmoud Atef
- **Prediction:**
  - At their best learning rate, AdamW and Adam land within the seed spread of each other.
  - SGD with Nesterov momentum is the most sensitive to the learning rate, but at its best it matches or beats the adaptive methods.
  - Adam-family methods reach 90% of their best VAL accuracy in fewer steps. RMSprop is the least stable at high learning rates.

## 5. Milestone 2 - VAE vs. VAE-GAN

- **Author:** Mahmoud Atef
- **Prediction:**
  - The VAE-GAN gets clearly lower FID and KID (sharper images) and a slightly higher VAL reconstruction MSE.
  - For both models, fitted-Gaussian samples score better than N(0, I) samples, and class-conditional classifier agreement is well above 10% chance, roughly 30-60%.
  - The VAE-GAN encoder's linear-probe accuracy is about the same as the VAE's, or slightly lower.

## 6. Milestone 2 - Generated Images as Training Data

- **Author:** Mahmoud Atef
- **Prediction:**
  - At 10% labels, ratios 0.25-0.5 give a small gain for the fine-tuned encoder that may not exceed the seed spread.
  - At 100% labels, there is no gain, or a loss at ratio 1, because the generated images are blurrier than real ones and the classifier learns from that mismatch.
