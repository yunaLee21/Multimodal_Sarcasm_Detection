# P13 report: inverse-sqrt class weighting + LA, then cRT

Pre-registration: `PROTOCOL.md` in this folder (with Amendment 1). Selection note: `data/server/outputs/p13_la_cw_crt/SELECTION.md`,
written 2026-12-04T07:08Z, before any P13 private-test scoring. All numbers below come from the artifacts listed in
the "Artifacts" section. Results are reported as observed.

## Answers

1. **Does class weighting add to LA? No. It hurts.** Pooled grouped OOF macro-F1 is A 0.365 and C 0.308, so C − A = −0.057
   (group bootstrap 95% CI [−0.071, −0.044]). C is lower in every fold, by −0.012 to −0.125. LA with τ = 1 already
   corrects for the prior. Adding w ∝ n_c^-1/2 corrects a second time. C then predicts `text` 1,987 times for 77 true
   examples, and `image` 2,535 times for 442. Stage-1 selection on the public test also became unstable: C_f1 kept its
   epoch-1 checkpoint, with a selection score of 0.249.
2. **Does cRT improve `text` F1? Not in a way the data can support.** cRT raises macro-F1, but the gain comes from `image`,
   not from `text`.
   - Pooled OOF `text` F1: A 0.020 → B 0.027, and C 0.023 → D 0.015. These rest on 8 → 9 and 24 → 3 true positives
     out of 77.
   - On the D side, cRT mainly removes C's `text` overprediction. `text` predictions drop from 1,987 to 316, with 1,963 →
     313 FP, but recall collapses from 0.312 to 0.039.
   - On the private test (7 `text` examples), D's `text` F1 per seed is 0.308, 0.043 and 0.000. A's is 0.000 in all
     three seeds. That is 4, 2 and 0 TP, far too few to read as an effect.
   - Macro-F1: D − A = +0.012 OOF with group CI [−0.003, +0.026], and +0.007 on the private test with group CI
     [−0.036, +0.044]. Both intervals include 0.
3. **Spread.**
   - Across folds (OOF macro-F1): A 0.343–0.376, B 0.346–0.381, C 0.235–0.355, D 0.371–0.385.
   - Across seeds (private test): A 0.389–0.414 and D 0.386–0.458.
   - The per-seed private-test D − A is +0.044, −0.023 and −0.001. The sign depends on the seed.

Overall: D (LA + cw + cRT) is the highest arm on pooled OOF, so it was selected under the pre-registered rule. However,
its edge over plain LA (A) is within noise on both OOF and the private test. Neither class weighting nor cRT gives a
reliable gain in `text` F1.

## Setup (short; full details in PROTOCOL.md)

- Model: frozen PhoBERT-base + frozen CLIP ViT-B/32, bidirectional cross-attention, and MLP head (Phase 11 `ca_la`).
- Training: LA τ = 1, AdamW lr 5e-4, wd 0.05, batch 16, ≤ 20 epochs, patience 5, checkpoint selected on public-test
  macro-F1.
- C differs from A only in `loss.class_weight=sqrt_inverse`. Resolved-config diff = {`name`, `loss.class_weight`}
  (`_checks/stage1_checks.json`).
- Weighting: w_c ∝ n_c^-1/2 with Σ_c w_c = 4. For fold 0 the weights are not 0.270, text 2.406, image 1.000, multi 0.324.
  The loss is `CrossEntropyLoss(weight=w, reduction="mean")(logits + log prior, y)`, i.e. Σ w_{y_i} ℓ_i / Σ w_{y_i}.
  This was checked numerically against a manual computation in every fold, to an absolute difference < 1e-5. The same
  check confirms that LA is applied before CE.
- cRT (B and D, identical settings):
  - Encoders, cross-attention, pooling and fusion are frozen and in eval mode. The input to the head is the cached
    `z = [t; i; t·i; |t−i|]` (2048-d).
  - A new `model.head` is trained with plain CE (no LA, no weights) and class-balanced sampling with replacement.
  - AdamW lr 5e-4, wd 0.05, batch 16, 10% warmup + linear decay, clip 1.0, AMP.
  - 2,255 steps per fold and 3,380 on the official split. The final-step head is kept.
- Folds: `folds_k3_s42.json` (grouped by caption/image duplicates), seed 42. Each held-out fold is scored only as OOF and
  never used for selection.

## Integrity checks (all passed)

| Check | Result |
|---|---|
| A vs C resolved configs differ only in `class_weight` | yes, all 3 folds |
| Train ∩ OOF = ∅; train ∪ OOF = 10,805 manifest IDs; no duplicate group across train/OOF; selection set = public test | yes, all folds |
| Cached-z head reproduces the forward-path logits (max abs diff) and saved stage-1 predictions | 0.0 and 100% argmax agreement, for train/val/eval in all 9 cRT runs (6 fold + 3 final) |
| Frozen tensors bit-identical before/after cRT | 426/426 in every run |
| Only head params have gradients; every head param received a non-zero first-step gradient and moved | yes, every run |
| B and D share draw sequence, train-ID order and initial head (SHA-256) | equal in every fold |
| Each cRT loads the exact stage-1 `best.pt` (sha256 recorded) | yes, all 6 fold runs; final D uses `final_C_s*` |
| Reused checkpoints not selected on the outer fold | no fold checkpoint reused. WS-B `tau100_f*` excluded. Final A (`p12_srw/final_tau100_s*`) is on the official split, selected on the public test |

## cRT sampling

| Run | Steps | Draws | Observed draws not / text / image / multi (expected each) | Unique sampled not / text / image / multi | `text` draws per unique |
|---|---|---|---|---|---|
| B=D f0 | 2,255 | 36,080 | 9,095 / 9,069 / 8,919 / 8,997 (9,020) | 3,615 / 51 of 51 / 295 of 295 / 2,689 | 177.8 |
| B=D f1 | 2,255 | 36,080 | 9,002 / 8,974 / 9,038 / 9,066 (9,020) | 3,628 / 52 of 52 / 294 / 2,694 | 172.6 |
| B=D f2 | 2,255 | 36,080 | 8,960 / 8,961 / 9,072 / 9,087 (9,020) | 3,602 / 51 of 51 / 295 / 2,705 | 175.7 |
| final D s42 | 3,380 | 54,080 | 13,501 / 13,629 / 13,411 / 13,539 (13,520) | 5,407 / 77 of 77 / 442 / 4,049 | 177.0 |
| final D s1 | 3,380 | 54,080 | 13,466 / 13,618 / 13,491 / 13,505 | 5,404 / 77 / 442 / 4,043 | 176.9 |
| final D s2 | 3,380 | 54,080 | 13,555 / 13,543 / 13,638 / 13,344 | 5,422 / 77 / 442 / 4,026 | 175.9 |

Each `text` training example is seen about 175 times during cRT. The head can memorise the 51–77 `text` vectors, which
fits the low `text` recall on held-out data.

## Fold stage: pooled OOF (n = 10,805; true counts not 6,062 / text 77 / image 442 / multi 4,224)

| Arm | Macro-F1 (4) | Macro-F1 (3, no text) | Accuracy | not P/R/F1 | text P/R/F1 | image P/R/F1 | multi P/R/F1 |
|---|---|---|---|---|---|---|---|
| A | 0.3649 | 0.480 | 0.609 | 0.822 / 0.564 / 0.669 | 0.011 / 0.104 / 0.020 | 0.148 / 0.127 / 0.137 | 0.558 / 0.733 / 0.634 |
| B | 0.3684 | 0.482 | 0.567 | 0.808 / 0.569 / 0.668 | 0.015 / 0.117 / 0.027 | 0.119 / 0.491 / 0.191 | 0.597 / 0.580 / 0.588 |
| C | 0.3080 | 0.403 | 0.436 | 0.879 / 0.428 / 0.576 | 0.012 / 0.312 / 0.023 | 0.076 / 0.437 / 0.130 | 0.570 / 0.450 / 0.503 |
| D | **0.3766** | **0.497** | 0.592 | 0.814 / 0.587 / 0.682 | 0.009 / 0.039 / 0.015 | 0.131 / 0.482 / 0.207 | 0.584 / 0.622 / 0.602 |

### `text` and the overprediction check

| Arm | `text` predicted (true 77) | TP | FP | FN | FP by true class (not / image / multi) | Mean P(text) | `image` predicted (true 442) |
|---|---|---|---|---|---|---|---|
| A | 714 | 8 | 706 | 69 | 361 / 14 / 331 | 0.167 | 378 |
| B | 602 | 9 | 593 | 68 | 372 / 20 / 201 | 0.080 | 1,827 |
| C | **1,987** | 24 | **1,963** | 53 | 1,137 / 44 / 782 | 0.251 | **2,535** |
| D | 316 | 3 | 313 | 74 | 182 / 8 / 123 | 0.040 | 1,620 |

- LA alone (A) already predicts `text` 9× more often than it occurs.
- Adding the class weight (C) raises this to 26×. Recall rises (0.10 → 0.31), but precision stays at about 1%. This is
  over-correction as defined in Amendment 1, item 7.
- The extra `text` FPs come mostly from true `not` and `multi`. Their proportions stay about the same as in A, so the
  weight shifts the decision threshold rather than finding a specific confusion.
- cRT pushes `text` predictions down and `image` predictions up, in both B and D. Balanced sampling of 442 `image`
  examples gives an `image` decision region that is too wide (1,620–1,827 predictions for 442 true), but `image` F1 still
  rises (0.137 → 0.19–0.21). That rise accounts for most of cRT's macro-F1 gain.

Confusion matrices (rows = true not/text/image/multi; columns = predicted):

```
A [[3421,361,142,2138],[29,8,1,39],[96,14,56,276],[617,331,179,3097]]
B [[3450,372,755,1485],[30,9,10,28],[63,20,217,142],[729,201,845,2449]]
C [[2596,1137,1084,1245],[16,24,14,23],[42,44,193,163],[298,782,1244,1900]]
D [[3557,182,640,1683],[31,3,6,37],[69,8,213,152],[712,123,761,2628]]
```

### Per fold

| Arm | Fold | Macro-F1 | text P / R / F1 | text TP / FP / predicted | image F1 | Stage-1 selected epoch (public-test score) |
|---|---|---|---|---|---|---|
| A | 0 | 0.343 | 0.000 / 0.000 / 0.000 | 0 / 17 / 17 | 0.100 | 2 / 7 run (0.394) |
| A | 1 | 0.360 | 0.010 / 0.120 / 0.018 | 3 / 301 / 304 | 0.097 | 2 / 7 (0.374) |
| A | 2 | 0.376 | 0.013 / 0.192 / 0.024 | 5 / 388 / 393 | 0.177 | 5 / 10 (0.380) |
| B | 0 | 0.380 | 0.035 / 0.154 / 0.057 | 4 / 111 / 115 | 0.178 | (A_f0) |
| B | 1 | 0.381 | 0.007 / 0.040 / 0.011 | 1 / 152 / 153 | 0.215 | (A_f1) |
| B | 2 | 0.346 | 0.012 / 0.154 / 0.022 | 4 / 330 / 334 | 0.182 | (A_f2) |
| C | 0 | 0.355 | 0.000 / 0.000 / 0.000 | 0 / 24 / 24 | 0.136 | 2 / 7 (0.393) |
| C | 1 | 0.235 | 0.009 / 0.160 / 0.018 | 4 / 423 / 427 | 0.115 | **1** / 6 (0.249) |
| C | 2 | 0.309 | 0.013 / 0.769 / 0.026 | 20 / 1,516 / 1,536 | 0.186 | 6 / 11 (0.346) |
| D | 0 | 0.371 | 0.009 / 0.038 / 0.014 | 1 / 111 / 112 | 0.190 | (C_f0) |
| D | 1 | 0.385 | 0.000 / 0.000 / 0.000 | 0 / 50 / 50 | 0.237 | (C_f1) |
| D | 2 | 0.371 | 0.013 / 0.077 / 0.022 | 2 / 152 / 154 | 0.193 | (C_f2) |

Fold-level `text` numbers rest on 25–26 true examples per fold, so they swing widely. For example, A and C each have one
fold with 0 `text` predictions and another with hundreds.

### Paired contrasts (OOF macro-F1, matched IDs, B = 10,000)

| Contrast | Point | Group bootstrap 95% CI | ID bootstrap 95% CI | Reading |
|---|---|---|---|---|
| B − A (cRT on LA) | +0.0035 | [−0.0115, +0.0183] | [−0.0075, +0.0143] | no detectable effect |
| C − A (add class weight) | **−0.0569** | [−0.0712, −0.0436] | [−0.0669, −0.0469] | clear harm |
| D − C (cRT on LA+cw) | **+0.0686** | [+0.0593, +0.0782] | [+0.0602, +0.0772] | cRT repairs C's head |
| D − B (cw stage 1, both cRT) | +0.0082 | [−0.0012, +0.0173] | [+0.00004, +0.0162] | small; group CI includes 0 |
| D − A (full pipeline vs LA) | +0.0117 | [−0.0027, +0.0259] | [+0.0003, +0.0231] | small; group CI includes 0 |
| (D − C) − (B − A) (interaction) | **+0.0651** | [+0.0485, +0.0817] | [+0.0527, +0.0779] | cRT helps far more after cw |

The interaction is large because C's stage-1 head is badly miscalibrated and cRT discards it. It does not show that
cw + cRT is better than either alone. D − A and D − B, the comparisons that matter, are within about 0.01, and their
grouped intervals include 0. The ID-level intervals are slightly narrower and just exclude 0. The grouped interval is
the pre-registered one.

Flips by true class (fixed / broken):

| Transition | not | text | image | multi |
|---|---|---|---|---|
| A → B | 480 / 451 | 9 / 8 | 167 / 6 | 256 / 904 |
| A → C | 81 / 906 | 19 / 3 | 152 / 15 | 106 / 1,303 |
| C → D | 1,102 / 141 | 1 / 22 | 74 / 54 | 1,175 / 447 |
| B → D | 440 / 333 | 2 / 8 | 42 / 46 | 511 / 332 |
| A → D | 520 / 384 | 3 / 8 | 166 / 9 | 375 / 844 |

For A → D, `text` loses 5 net examples and `image` gains 157 net. The macro-F1 gain is an `image` gain bought with
`multi` recall.

## Selection

Pre-registered rule: the highest pooled OOF 4-class macro-F1. D (0.3766) beat B (0.3684), A (0.3649) and C (0.3080),
with no tie, so **D was selected**. Only A and D were scored on the private test. The `final_C_s*` stage-1 runs were
trained with `train.eval_test=false` and never scored there.

## Final stage: official split, seeds 42 / 1 / 2, private test (n = 1,504; text 7, image 40)

Stage 1 of D (`final_C_s*`) selected epochs 1, 11 and 19, with public-test scores of 0.370, 0.381 and 0.392. Seed 42 is
again the epoch-1 failure mode.

| Arm | Seed | Public test (selection) | Private macro-F1 (4) | Macro-F1 (3) | Acc | text P / R / F1 | text TP / FP / pred | image P / R / F1 | image pred |
|---|---|---|---|---|---|---|---|---|---|
| A | 42 | 0.391 | 0.414 | 0.552 | 0.749 | 0 / 0 / 0 | 0 / 0 / 0 | 0.120 / 0.275 / 0.167 | 92 |
| A | 1 | 0.382 | 0.410 | 0.546 | 0.751 | 0 / 0 / 0 | 0 / 19 / 19 | 0.101 / 0.200 / 0.134 | 79 |
| A | 2 | 0.404 | 0.389 | 0.519 | 0.765 | 0 / 0 / 0 | 0 / 5 / 5 | 0.081 / 0.075 / 0.078 | 37 |
| D | 42 | 0.380 | 0.458 | 0.508 | 0.653 | 0.211 / 0.571 / 0.308 | 4 / 15 / 19 | 0.061 / 0.475 / 0.108 | 312 |
| D | 1 | 0.358 | 0.386 | 0.501 | 0.626 | 0.023 / 0.286 / 0.043 | 2 / 84 / 86 | 0.074 / 0.500 / 0.129 | 271 |
| D | 2 | 0.375 | 0.388 | 0.518 | 0.676 | 0 / 0 / 0 | 0 / 9 / 9 | 0.108 / 0.425 / 0.172 | 158 |
| **mean A** | | 0.392 | **0.404** | 0.539 | 0.755 | text F1 0.000 | | image F1 0.126 | |
| **mean D** | | 0.371 | **0.411** | 0.509 | 0.652 | text F1 0.117 | | image F1 0.136 | |

- **D − A (private, macro-F1 averaged over seeds inside each replicate): +0.007.**
  - Group bootstrap 95% CI [−0.036, +0.044], P(≤ 0) = 0.45. The unit is the caption/image duplicate group: 1,225 units,
    101 of them with more than one example.
  - ID bootstrap 95% CI [−0.021, +0.033].
- Per-seed D − A: +0.044, −0.023, −0.001.
- D's private gain comes entirely from `text`: on 7 examples, 4 / 2 / 0 TP. That is enough to move 4-class macro-F1 by
  about 0.08 in a single seed (seed 42). D's 3-class macro-F1 is lower than A's in every seed (0.509 vs 0.539 mean),
  because cRT moves predictions to `image` (158–312 predicted for 40 true) at the cost of `multi` and `not`.
- On the public test (used for selection), D is below A in every seed (0.371 vs 0.392 mean).

## Deviations and caveats

1. **Stage-1 selection set.** Stage-1 checkpoints were selected on the official public test, following Phase 11, not on
   an inner split of each fold's training portion. That public test has only 1 `text` example, so the stage-1
   checkpoint choice is essentially blind to `text`. This made C's selection unstable: C_f1 and final_C_s42 both kept
   their epoch-1 checkpoint.
2. **No WS-B fold checkpoints reused.** `p12_srw/tau100_f*` were selected on the outer fold, so A was retrained in every
   fold. Final A reuses `p12_srw/final_tau100_s*`, trained at commit b0a772c. Its resolved configs are identical, and
   the training code is unchanged since then: only `analysis/image_dependence.py` differs.
3. **cRT re-run.** The first D_f0 cRT failed its own forward-path check: max logit diff 0.00195, argmax agreement
   0.99986. The cause was re-applying the head at batch 512 while the forward pass used batch 64 (fp16 GEMM results
   depend on batch shape). Head re-application now uses `train.eval_batch_size`. All B and D outputs were deleted and
   all six fold cRT runs were redone. Every check gave 0.0 diff. No result from the failed version was read.
4. **Background launch delay.** Background jobs started 25–30 minutes after being queued, apparently while waiting for
   approval. This affects timing only.
5. **`reports/results/results.md`.** `train.py` appended rows for the P13 runs. The smoke-run rows were reverted.
6. **Private test.** It was already inspected in Phases 10–12 and has only 7 `text` examples. It is an additional
   benchmark, not confirmatory evidence. The 3 seeds share data and the stage-1 recipe, so they are not independent
   observations. The interval resamples test groups, not seeds.
7. **Interpretation.** cRT's effect shows that classifier-side rebalancing changes the decision regions, mainly
   enlarging `image`. It does not show that the frozen representation is free of class bias. `text` remains
   unrecoverable from `z` with 51–77 training examples, even when each one is sampled about 175 times.
8. **Uncommitted code.** Base commit 0380d94 plus a working-tree diff (`_provenance/working_tree.diff`). The new configs
   and scripts are untracked, with SHA-256 hashes in `_provenance/untracked_sha256.txt`. Nothing was committed.

## Artifacts

Root: `data/server/outputs/p13_la_cw_crt/` (symlink to `/data/Phat/vimmsd_outputs/p13_la_cw_crt/`)

| What | Path |
|---|---|
| Stage-1 fold runs | `A_f{0,1,2}_s42/`, `C_f{0,1,2}_s42/`. Each has `best.pt`, `config.json`, `history.json`, `run.log`, `oof_predictions.csv`, `val_predictions.csv` |
| cRT fold runs | `B_f*_s42/`, `D_f*_s42/`. Each has `crt_head.pt`, `crt_meta.json` (checks, digests, stage-1 sha256), `sampling.json`, `crt.log`, `{val,eval}_predictions.csv`, metrics |
| Fold analysis | `analysis_folds/results.json`, `per_fold.csv`, `oof_predictions_all_arms.csv` (ID-keyed) |
| Stage-1 pre-run checks | `_checks/stage1_checks.json` |
| Selection | `SELECTION.md` |
| Final runs | `final_C_s{42,1,2}/` (stage 1, not scored on private), `final_D_s{42,1,2}/` (`test_predictions.csv` = private) |
| Final A (reused) | `data/server/outputs/p12_srw/final_tau100_s{42,1,2}/` |
| Final analysis | `analysis_final/results.json`, `per_seed.csv` |
| Provenance | `_provenance/`: base commit, `working_tree.diff`, git status, untracked hashes, script copies, plans, fold manifest + sha256, protocol hash history |
| Private-test log | `data/server/outputs/p12_srw/_private_test_log.md` (copy in `_provenance/private_test_log_after_p13.md`) |
| Logs | `stage1_folds.log`, `crt_folds.log`, `stage1_final.log`, `crt_final.log` |
| Smoke test | `data/server/outputs/p13_la_cw_crt_smoke/` |

Code: `configs/experiments/p13_la_cw_crt_{folds,final}.yaml`, `scripts/analysis/p13/{crt.py,analyze.py,verify_stage1.py,smoke.sh,run_crt_folds.sh,run_crt_final.sh}`.
The fold mode `data.fold.val_source=public_test` is implemented in `src/vimmsd/data/dataset.py`, with a test in
`tests/test_splits.py`.

## Reproduce

```bash
cd /home/tltest/Multimodal_Sarcasm_Detection
export VIMMSD_ENV=server PY=/home/tltest/.conda/envs/tlenv-sarcasm/bin/python
O=data/server/outputs/p13_la_cw_crt

$PY scripts/analysis/p13/verify_stage1.py --out $O/_checks/stage1_checks.json      # config diff, splits, loss check
bash scripts/analysis/p13/smoke.sh                                                    # 20-step stage 1 + 60-step cRT
$PY scripts/run_experiments.py --plan configs/experiments/p13_la_cw_crt_folds.yaml --gpu-ids 0 > $O/stage1_folds.log 2>&1
bash scripts/analysis/p13/run_crt_folds.sh > $O/crt_folds.log 2>&1                   # B, D per fold
$PY scripts/analysis/p13/analyze.py folds                                             # pooled OOF, contrasts, bootstrap
$PY scripts/run_experiments.py --plan configs/experiments/p13_la_cw_crt_final.yaml --gpu-ids 0 > $O/stage1_final.log 2>&1
bash scripts/analysis/p13/run_crt_final.sh > $O/crt_final.log 2>&1                   # D on official split, scores private test
$PY scripts/analysis/p13/analyze.py final \
    --arms 'A=data/server/outputs/p12_srw/final_tau100_s{seed}' 'D=data/server/outputs/p13_la_cw_crt/final_D_s{seed}'
```

Each cRT run takes about 2.5 min (feature caching included) on a shared RTX 5070. Stage-1 runs take 10–35 min each,
depending on when early stopping triggers.
