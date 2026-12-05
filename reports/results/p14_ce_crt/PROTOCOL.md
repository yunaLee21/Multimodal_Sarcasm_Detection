# P14 protocol: original cRT on CE vs LA representations (pre-registered)

Written 2026-12-04, after the smoke test (`data/server/outputs/p14_ce_crt_smoke/`, 20-step runs, no metric read for
any decision) and **before any P14 full stage-1, cRT or probe result existed**. Later changes go in the report's
"Deviations" section and are not edited in here.

## Question

Does original classifier retraining (cRT; Kang et al., ICLR 2020; Holste et al., 2022) work better on representations
learned with plain cross-entropy (CE) than on those learned with Logit Adjustment (LA, τ = 1)? Does it improve 4-class
macro-F1 and F1 for the rare `text` class?

## Arms

| Arm | Stage 1 (representation + original head) | Stage 2 |
|---|---|---|
| A | LA τ = 1: `CE(logits + log prior, y)` | none: original head |
| B | exact final checkpoint of A | cRT |
| E | plain CE: `CE(logits, y)` | none: original head |
| F | exact final checkpoint of E | cRT, identical to B |

## Stage 1 (A, E)

- Architecture and settings are Phase 11 controlled `ca_la` / `ca_ce`
  (`data/server/outputs/p11_controlled/resolved_configs/`):
  - frozen PhoBERT-base and frozen CLIP ViT-B/32, both in eval mode while training (`TextEncoder.train` /
    `ImageEncoder.train` keep the frozen model in eval)
  - bidirectional cross-attention (1 layer, 8 heads, hidden 512), fusion `[t; i; t·i; |t−i|]`, MLP head with dropout 0.3
  - AdamW, lr_head 5e-4, weight decay 0.05, batch 16, linear schedule with 10% warmup, AMP, grad clip 1.0
  - pad resize, no image or caption augmentation, no mixup, no class weight
  - natural sampling (`data.sampler=random`: one shuffled permutation per epoch, so each class is drawn exactly n_c
    times per epoch)
- **Change from Phase 11: checkpoint selection.** Each run gets a fixed budget of **20 epochs**. That is the Phase 11
  maximum, with the same linear schedule over 20 epochs. **The final epoch's checkpoint is kept**
  (`train.checkpoint_selection=last`, `train.early_stop_patience=0`).
  - The public test stays as the `val` split only so per-epoch curves can be logged. It chooses nothing.
  - The held-out fold is the separate `oof` split and is scored only once, after training.
  - No hyper-parameter tuning, so no inner validation split is needed.
- A and E differ only in `loss.name`. This is checked on the resolved configs: the diff is {`name`, `loss.name`}.
  `loss.tau` is ignored by CE. Both losses match a manual computation exactly (abs diff 0.0 in every fold;
  `_checks/stage1_checks.json`).
- Class frequencies for the LA prior are counted on the fold's actual training portion before any resampling:
  - fold 0: 4,041 / 51 / 295 / 2,816
  - fold 1: 4,042 / 52 / 294 / 2,816
  - fold 2: 4,041 / 51 / 295 / 2,816

## Stage 2: cRT (B, F; identical; settings carried over unchanged from P13)

- Load the exact stage-1 `best.pt`, which here is the final-epoch checkpoint; this is checked through
  `checkpoint_is_final_epoch` and sha256.
- Whole model in eval mode. Cache `z` from the unchanged forward path.
  - Tolerance: the cached-z head must reproduce the forward logits with max abs diff ≤ 1e-2 and 100% argmax agreement.
    The smoke test observed 0.0.
  - The saved stage-1 predictions must also be reproduced.
- Freeze everything outside `model.head`: PhoBERT, CLIP, projections, cross-attention with its LayerNorms/FFN,
  pooling and concatenation.
- Reinitialize `model.head` (Dropout → Linear(2048, 512) → GELU → Dropout → Linear(512, 4)) with seed 42 and train only
  that head.
- Loss: plain CE, no LA, no class weight, raw-logit argmax at inference.
- Sampling: class-balanced, P(class) = 1/4, with replacement, over the fold's training portion.
- Optimizer: AdamW (β 0.9/0.999, ε 1e-8), lr 5e-4, wd 0.05, batch 16, 10% warmup then linear decay, grad-norm clip 1.0,
  AMP fp16, head dropout 0.3 active.
- Budget: 5 × ceil(n_train / 16) steps (2,255 per fold; 3,380 on the official split). The head after the final step is
  kept.
- Matched randomness: B and F in a fold share the cRT seed, the draw sequence, the train-ID order and the initial head.
  Their SHA-256 digests are compared.
- Integrity checks; any failure aborts the run:
  - every non-head parameter and persistent buffer is bit-identical
  - non-persistent buffers are unchanged
  - no non-head module is in train mode
  - only head parameters get gradients
  - every head parameter moves
- Report draws per class, unique examples sampled per class, `text` draws per unique example, and the loss curve
  (per step in `loss_curve.csv`, per pass in `crt_meta.json`).

## Folds and evaluation

- Folds: existing grouped manifest `data/processed/empirical/splits/folds_k3_s42.json`. Union-find over normalized
  caption or image MD5, StratifiedGroupKFold with k = 3 and seed 42. Seed 42 for every fold run.
- **Previous checkpoints are not reused.** P13 `A_f*` and `B_f*` and P12 `tau100_f*` were selected on the public test
  or the outer fold, with early stopping, so they differ from this protocol. A and B are retrained.
- Metrics:
  - pooled OOF and per fold: 4-class macro-F1, accuracy, per-class P/R/F1/support, confusion matrix, predicted counts
    per class
  - TP/FP/FN for `text` and `image`
  - stage-1 train-loss curves and cRT loss curves
- Paired contrasts on matched IDs: E−A, B−A, F−E, F−B, F−A and (F−E)−(B−A), for macro-F1, `text` F1 and `image` F1.
- Bootstrap:
  - B = 10,000 replicates
  - the resampling unit is the duplicate group from the fold manifest; an example's weight is the number of times its
    group was drawn
  - percentile 95% interval
  - numpy `default_rng` seed 20261204, plus an ID-level bootstrap with seed 20261205 for reference
- Flips by true class: A→E, A→B, E→F, B→F, A→F.

## Representation analysis (fixed now)

- Features: cached `z` of A's and E's final checkpoints (saved by the B and F cRT runs), fold training portion and
  held-out fold.
- Probes, with identical settings for both representations:
  - one-vs-rest for `text` and for `image`
  - `StandardScaler` fitted on the training portion
  - `LogisticRegression` with L2, C = 1.0, lbfgs, max_iter 5000, no class weight
  - fit on the training portion only, scored on the held-out fold
- Metrics:
  - per-fold and pooled-OOF average precision and ROC-AUC
  - PR curves
  - grouped bootstrap (B = 10,000, seed 20261210 + class index) for probe_CE − probe_LA
- The same AP/AUC is computed for each arm's own class probability (A, B, E, F). AP does not depend on a threshold, so
  it separates ranking quality from shifts in prediction frequency.
- No UMAP or t-SNE. Visualization is not evidence, and the probes answer the question directly.
- A failed cRT is not read as proof that the representation is biased.

## Selection rule (fixed now)

1. Choose the arm with the highest pooled OOF 4-class macro-F1 among A, B, E and F. On a tie at 3 decimals, prefer
   the simpler arm, in the order A, E, B, F. Minority-class P/R/F1 are diagnostics only.
2. If E or F (a new configuration) is selected, train it and the LA baseline A on the official split with seeds
   42, 1 and 2:
   - train 10,805, public test for monitoring only, test = full private test of 1,504
   - same fixed 20-epoch final-checkpoint stage 1
   - if F is selected, the same cRT with 3,380 steps on the official E checkpoints
   - A is retrained, because `p12_srw/final_tau100_s*` were selected on the public test
3. If A or B is selected, no new configuration won. There is no private-test scoring, and the report says so.
4. Each final run is scored on the private test once. There is no tuning on it.
5. Caveats on the private test:
   - it was already inspected in Phases 10–13 and has only 7 `text` examples
   - the 3 seeds share data, so they are not independent observations
   - intervals resample test duplicate groups and average over seeds inside each replicate
   - a higher mean is not, by itself, a reliable improvement

## Reading rules

- A `text` gain is called an improvement in minority-class recognition only if precision and F1 rise, not just recall
  with many more false positives.
- Gains whose grouped 95% interval includes 0 are reported as not distinguishable from 0.
