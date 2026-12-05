# P13 protocol: class weighting + LA, then cRT (pre-registered)

Written 2026-12-04, **before any P13 stage-1 or cRT result existed**. Changes after this point are listed in
the report's "Deviations" section, not edited in here.

## Question

Does inverse-square-root class weighting add value to Logit Adjustment (LA, τ = 1) for the Phase 11 cross-attention
model, and does classifier retraining (cRT) improve F1 for the rare `text-sarcasm` class while keeping 4-class
macro-F1?

## Reference configuration (stage 1)

Phase 11 controlled `ca_la` (`data/server/outputs/p11_controlled/resolved_configs/ca_la_s42.overrides`):
frozen PhoBERT-base + frozen CLIP ViT-B/32, bidirectional cross-attention (1 layer, 8 heads, hidden 512), flat MLP
head (dropout 0.3), LA τ = 1.0, AdamW lr_head 5e-4, weight decay 0.05, linear schedule with 10% warmup, batch 16,
≤ 20 epochs, early-stopping patience 5, AMP, random sampler, pad resize, no image/caption augmentation, checkpoint =
best 4-class macro-F1 on the selection set. Inference: argmax of raw logits.

## Arms

| Arm | Stage 1 | Stage 2 |
|---|---|---|
| A | LA | none: evaluate the stage-1 head |
| B | exact `best.pt` of A | reinitialise head, cRT |
| C | LA + `loss.class_weight=sqrt_inverse` | none |
| D | exact `best.pt` of C | the same cRT as B |

- A → C changes only `loss.class_weight` (checked on resolved configs). Weights are 1/sqrt(n_c) normalised to mean 1,
  with n_c counted on the fold's training portion as loaded (no resampling exists in stage 1: random sampler).
- LA implementation: `CrossEntropyLoss(weight=w)(logits + τ·log prior, y)` (`src/vimmsd/training/losses.py`), so the
  logit shift is applied before CE and the weight is `w[y]` for each example (PyTorch weighted mean:
  Σ w_{y_i}·ℓ_i / Σ w_{y_i}). Prior = class frequencies of the same training portion.

## Folds and selection sets

- Folds: the existing grouped 3-fold manifest `data/processed/empirical/splits/folds_k3_s42.json` (union-find
  over identical normalised caption or image MD5, StratifiedGroupKFold, seed 42; 10,805 train IDs).
- Seed 42 for all fold runs.
- **Stage-1 checkpoint selection / early stopping uses the official public test (1,413; Phase 11's rule), never the
  held-out fold.** The held-out fold is a separate `oof` split (`data.fold.val_source=public_test`). Therefore the
  WS-B `p12_srw/tau100_f*` checkpoints (selected on the held-out fold) are **not** reused; A is retrained.
- The private test is not touched during the fold stage.

## cRT (identical for B and D; fixed now, no tuning)

- Load the exact stage-1 `best.pt`; whole model in eval mode; cache the pre-head vector `z` from the unchanged forward
  path (valid because train and eval transforms are identical when augmentation is off). Check that the stage-1 head
  on cached `z` reproduces the forward logits and the saved stage-1 predictions.
- Freeze all parameters; reinitialise the head (same MLP, seed = stage-1 seed); train only the head.
- Loss: standard CE (no LA, no class weight). Sampling: class-balanced, P(class) = 1/4, with replacement, over the
  same training portion as stage 1.
- AdamW lr 5e-4, weight decay 0.05, batch 16, linear warmup 10% + linear decay, grad clip 1.0, AMP. Head dropout 0.3
  active during cRT.
- Budget: 5 × ceil(n_train / 16) optimizer steps (folds: n_train ≈ 7,203 → 2,255 steps; official: 10,805 → 3,380).
- Selection rule: the head after the final step. Neither the held-out fold, the public test nor the private test
  chooses anything. No hyper-parameter tuning is planned; if it became necessary it would use an inner split of each
  fold's training portion and be reported as a deviation.
- Report expected and observed draws per class, unique examples sampled per class, and `text` draws per unique example.

## Metrics and comparisons (fold stage)

- Primary: 4-class macro-F1 on the pooled out-of-fold predictions (all 10,805 train IDs, one prediction each).
- Also: per-fold macro-F1; per-class precision/recall/F1/support; confusion matrix; number of `text` predictions;
  `text` TP/FP/FN.
- Paired differences on matched IDs: B−A, C−A, D−C, D−B. 95% intervals by bootstrap (B = 10,000) over the
  caption/image duplicate groups stored in the fold manifest (a group is resampled as a unit), plus an ID-level
  bootstrap for reference.

## Selection rule for the private test (fixed now)

1. Choose the arm with the highest pooled OOF 4-class macro-F1. If arms tie at 3 decimals, prefer the simpler arm in the
   order A, C, B, D.
2. Train the selected arm and the LA baseline (A) on the official split (train 10,805 / selection = public test /
   test = private test) with seeds 42, 1, 2, under the same settings. A's existing official runs
   (`p12_srw/final_tau100_s*`, identical settings, reproduce Phase 11 `ca_la`) are reused only if their resolved
   configs match; otherwise A is retrained. B/D on the official split apply the cRT above to the official stage-1
   checkpoints (budget 3,380 steps).
3. If A is selected, only A is evaluated on the private test; the other arms are not scored there.
4. Private test scored once per final run. It was already inspected in Phases 10–12 and contains only 7 `text`
   examples, so it is a re-used benchmark, not a fresh held-out estimate.

## Amendment 1: additional controls (2026-12-04, before any cRT run or outer-fold analysis)

The stage-1 fold runs were already training when these controls were added. No P13 OOF metric had been read.

1. **Matched B/D randomness.** Within a fold, B and D use the same cRT seed (42, the stage-1 seed). That seed sets the
   head initialization (`torch.manual_seed` just before the head is built), the class-balanced draw sequence
   (`torch.Generator`), and the head dropout RNG. The training portion and its label order are identical for A and C, so
   the draw sequence is identical. `crt_meta.json` records SHA-256 digests of the draw sequence, the train-ID order and
   the initial head. The analysis checks they are equal for B and D in every fold.
2. **Head boundary.** The classification head is `model.head`: Dropout → Linear(2048, 512) → GELU → Dropout →
   Linear(512, 4). Everything that produces its input `z` is frozen and runs in eval mode during cRT. That covers PhoBERT,
   CLIP vision, the text/image input projections, the cross-attention blocks with their LayerNorms and FFNs, masked mean (text) and plain mean (image)
   pooling, and the `[t; i; t·i; |t−i|]` concatenation. Only `model.head` is newly initialized and trained.
3. **Loss conventions.** Stage 1 of C uses `nn.CrossEntropyLoss(weight=w, reduction="mean")` on `logits + τ·log prior`:
   the batch loss is Σ w_{y_i} ℓ_i / Σ w_{y_i}, a weighted mean normalized by the batch's weight sum. Class weights are
   w_c = n_c^{-1/2}, rescaled so that Σ_c w_c = 4 (mean over classes = 1, not mean over samples). For fold 0 these are
   not 0.270, text 2.406, image 1.000, multi 0.324. cRT and its inference use plain unweighted CE and raw-logit argmax,
   with no logit adjustment and no class weighting.
4. **Checkpoint reuse.** No fold checkpoint is reused. The WS-B `tau100_f*` checkpoints were selected on the outer fold,
   so they are excluded. The final-stage reuse of `p12_srw/final_tau100_s*` is allowed only if their resolved config
   shows `data.split=official` with no fold manifest. That means selection on the public test, as for all final runs.
   Otherwise A is retrained.
5. **Exact cRT settings** (as in the cRT section, fixed): AdamW (β = 0.9/0.999, ε = 1e-8), lr 5e-4, weight decay 0.05,
   batch 16, 2,255 optimizer steps per fold (3,380 on the official split), warmup 10% then linear decay, grad-norm clip
   1.0, AMP fp16, sampling with replacement at P(class) = 1/4, and the final-step head as the selection rule.
6. **Additional contrasts.** Report D−A and the interaction (D−C)−(B−A), alongside B−A, C−A, D−C and D−B. Each uses the
   same paired grouped bootstrap.
7. **Minority-class reading.** Report `text` recall, precision and F1 separately, with TP/FP/FN and the number of
   `text` predictions. Over-correction check for LA + class weighting: compare predicted vs true class counts for every
   arm, find which true classes the `text` false positives come from, and compute the mean predicted `text` probability.
   A `text` prediction count well above `text` support, with precision falling, is read as overprediction or excessive
   prior correction.
8. **Selection metric.** Pooled grouped OOF 4-class macro-F1 only. Minority-class F1 is not used for selection, so no
   degradation margin is needed.
9. **Private test.** Treated as an additional benchmark evaluation on a set already inspected, not as confirmatory
   evidence. Seeds are not independent observations. Private-test intervals resample test examples (or duplicate
   groups) once per replicate and average over the 3 seeds inside each replicate. Seed spread is reported separately.
10. **Interpretation.** A cRT gain is read as evidence that rebalancing on the classifier side helps. It does not show
    that the frozen representation is free of class bias.
