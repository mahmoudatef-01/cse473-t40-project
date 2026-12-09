\# Experiment Predictions — Team T40



> Rule: Commit what you expect and why (with the author's name) BEFORE running each main study.



\## 1. Milestone 1 — VAE Hyperparameter Settings (Runs 1–6)

\* \*\*Author:\*\* Mahmoud Atef Mohamed

\* \*\*Prediction:\*\* Increasing latent dimension will reduce reconstruction error up to a saturation point, while larger beta values will enforce stronger KL regularization and risk posterior collapse unless KL warm-up is turned on.



\## 2. Milestone 1 — Classifiers \& 10% Label Efficiency

\* \*\*Author:\*\* Mahmoud Atef Mohamed

\* \*\*Prediction:\*\* At 100% labels, end-to-end fine-tuning will match or slightly beat the supervised baseline, whereas at 10% labels the pretrained VAE encoder features will outperform training from random initialization.



\## 3. Milestone 2 — Three Advanced Classifiers

\* \*\*Author:\*\* \[Member Name]

\* \*\*Prediction:\*\* \[Commit before running]



\## 4. Milestone 2 — Optimiser Study

\* \*\*Author:\*\* \[Member Name]

\* \*\*Prediction:\*\* \[Commit before running]



\## 5. Milestone 2 — VAE vs. VAE-GAN

\* \*\*Author:\*\* \[Member Name]

\* \*\*Prediction:\*\* \[Commit before running]



\## 6. Milestone 2 — Generated Images as Training Data

\* \*\*Author:\*\* \[Member Name]

\* \*\*Prediction:\*\* \[Commit before running]

\## Phase 3 Pre-Experiment Predictions (Downstream Classifiers \& 10% Label Efficiency)

\* \*\*Logged By:\*\* Mahmoud Atef Mohamed (`@mahmoudatef-01`)

\* \*\*Pretrained Backbone:\*\* `vae\_run3\_z128\_best.pt` ($d\_z = 128$, $\\beta\_{\\max} = 1.0$, 128/128 active units)

\* \*\*Predictions:\*\*

&#x20; 1. \*\*100% Label Budget (11,700 images):\*\* End-to-end fine-tuning (`cls\_finetune\_100pct`) will achieve the highest Test Top-1 accuracy and Macro-F1 by adapting low-level convolutional filters to discriminative object features, outperforming the supervised baseline from scratch (`cls\_scratch\_100pct`) and the frozen linear/MLP probe (`cls\_frozen\_100pct`).

&#x20; 2. \*\*10% Label Efficiency (1,170 images):\*\* Both pretrained regimes (`cls\_finetune\_10pct` and `cls\_frozen\_10pct`) will substantially outperform `cls\_scratch\_10pct`, because training a 4-layer CNN from random initialization on only 117 images per class will overfit quickly, whereas the VAE encoder already captures reusable edge, color, and shape representations from unlabeled images.

&#x20; 3. \*\*Class Confusion:\*\* Fine-grained canine breeds (`basset` vs. `beagle`) and visually complex outdoor categories (`patas`, `bulbul`) will show the highest off-diagonal confusion in Figure 6, whereas structurally distinct classes (`triumphal arch`, `football helmet`) will achieve the highest per-class recall.

