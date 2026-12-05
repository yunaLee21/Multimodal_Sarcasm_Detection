# P14: original classifier retraining (cRT) on CE vs LA representations

Date: 2026-12-04. Protocol: [`PROTOCOL.md`](PROTOCOL.md). It was pre-registered after the smoke test and before any
full result; its SHA history is in `_provenance/protocol_sha256_history.txt`. Outputs are in
`data/server/outputs/p14_ce_crt/`, a symlink to `/data/Phat/vimmsd_outputs/p14_ce_crt`. Base commit is `0380d94`,
with uncommitted changes listed under Deviations.

## Short answer

Classifier-side rebalancing doesn't fix this task.

- **Macro-F1:** cRT does not improve over plain CE.
  - F − E = −0.002, 95% CI [−0.006, +0.003].
  - On LA features it is slightly negative: B − A = −0.004, CI [−0.010, +0.002].
- **`text`:** no arm recognizes `text`.
  - Out of fold, A finds 9 of 77 `text` examples with 700 false positives (precision 0.013).
  - Every other arm finds 0 to 5.
  - On the private test (7 `text` examples), all six final runs get `text` F1 = 0.
- **Representations:** linear probes on the frozen features rank `text` near chance on both CE and LA features. Pooled
  AP is 0.009 against a prevalence of 0.007.
- **Why E was selected:** E (plain CE) has the best pooled out-of-fold macro-F1 and was selected by the pre-registered
  rule.
  - Its lead over LA is +0.009, CI [−0.004, +0.021] out of fold, and +0.009, CI [−0.009, +0.026] on the private test.
    Neither interval excludes 0.
  - The lead comes from predicting the rare classes less often, not from better discrimination.

## 1. Setup

The full specification is in `PROTOCOL.md`; this is a summary.

- **Stage 1 (A = LA τ=1, E = CE):**
  - Phase 11 controlled architecture: frozen PhoBERT-base and frozen CLIP ViT-B/32, both in eval mode;
    bidirectional cross-attention; fusion `[t; i; t·i; |t−i|]`; MLP head.
  - AdamW lr 5e-4, wd 0.05, batch 16, AMP.
  - Natural sampling, no class weight, no augmentation or mixup.
  - **Fixed 20 epochs; the final checkpoint is kept.**
  - `verify_stage1.py` checked the following (`_checks/stage1_checks.json`):
    - The resolved A and E configs differ only in {`name`, `loss.name`}.
    - The loss matches a manual computation with abs diff 0.0.
    - The sampler is natural (`build_train_sampler` → None).
    - The LA prior is counted on the fold's training portion.
- **cRT (B on A, F on E):**
  - Exact final checkpoint, verified by sha256 and `checkpoint_is_final_epoch`.
  - Whole model frozen in eval mode; head reinitialized with seed 42 and trained alone.
  - Plain CE; class-balanced sampling with replacement.
  - 5 × ceil(n_train/16) = 2,255 steps; the head after the final step is kept.
  - Raw-logit argmax, with no LA at inference.
- **Folds:** `folds_k3_s42.json`, 3 grouped folds with seed 42.
  - The held-out fold (`oof` split) is scored once, after training.
  - The public test is logged per epoch for monitoring only and selects nothing.

### cRT integrity checks (`crt_meta.json` in each B/F run)

All of these passed in all 6 runs:

- Cached `z` reproduces the forward logits with max abs diff 0.0 and 100% argmax agreement.
- The saved stage-1 predictions are reproduced.
- Every non-head parameter, persistent buffer and non-persistent buffer is bit-identical.
- No frozen module is in train mode.
- Only head parameters get gradients, and every head parameter moved.
- B and F share identical seed, draw sequence, train-ID order and initial-head digests in every fold
  (`bf_determinism_equal`).

### cRT sampling (identical for B and F within a fold)

| Fold | Training counts (not/`text`/`image`/multi) | Draws per class (not/`text`/`image`/multi) | Unique examples sampled | `text` draws per unique `text` example |
|---|---|---|---|---|
| 0 | 4041 / 51 / 295 / 2816 | 9095 / 9069 / 8919 / 8997 | 3615 / 51 / 295 / 2689 | 177.8 |
| 1 | 4042 / 52 / 294 / 2816 | 9002 / 8974 / 9038 / 9066 | 3628 / 52 / 294 / 2694 | 172.6 |
| 2 | 4041 / 51 / 295 / 2816 | 8960 / 8961 / 9072 / 9087 | 3602 / 51 / 295 / 2705 | 175.7 |

- Each run made 36,080 draws, about 9,020 expected per class.
- All `text` and `image` examples were sampled; about 3,600 `not` and 2,700 `multi` were.
- Each `text` example was seen about 175 times.

### Loss curves (`analysis_folds/loss_curves.png`; cRT per step in `{B,F}_f*/loss_curve.csv`)

- **Stage-1 training loss** falls from about 0.79 to 0.10–0.13 for A, and from about 0.82 to 0.075–0.092 for E, by
  epoch 20.
- **cRT loss per pass:**

  | Run | Pass 1 → 5 |
  |---|---|
  | B f0 | 0.311 → 0.105 |
  | B f1 | 0.280 → 0.082 |
  | B f2 | 0.313 → 0.104 |
  | F f0 | 0.173 → 0.047 |
  | F f1 | 0.212 → 0.059 |
  | F f2 | 0.167 → 0.029 |

- Balanced-sampling loss stays low even though about 25% of each batch is drawn from only 51 to 52 `text` examples.
  The head fits those examples on the training side, and this does not carry over to the held-out fold (Section 2).
  - On the CE features, cRT loss is lower from the first pass.
  - The CE features of the training examples are already close to separable, including `text`, because stage 1 fit
    them; they are not separable on held-out data.

## 2. Out-of-fold results (pooled n = 10,805; per fold about 3,600)

Source: `analysis_folds/results.json` and `per_fold.csv`. True counts: not 6062, `text` 77, `image` 442, multi 4224.

### Pooled

| Arm | Macro-F1 | Acc | not P/R/F1 | `text` P/R/F1 | `image` P/R/F1 | multi P/R/F1 | Predicted (not/`text`/`image`/multi) |
|---|---|---|---|---|---|---|---|
| A: LA | 0.3496 | 0.577 | .707/.654/.679 | .013/.117/.023 | .132/.192/.157 | .566/.515/.540 | 5612 / 709 / 642 / 3842 |
| B: LA + cRT | 0.3458 | 0.584 | .706/.665/.685 | .009/.065/.016 | .120/.174/.142 | .561/.520/.540 | 5708 / 544 / 642 / 3911 |
| **E: CE** | **0.3587** | **0.632** | .692/.723/.707 | .000/.000/.000 | .209/.129/.159 | .572/.564/.568 | 6340 / 24 / 273 / 4168 |
| F: CE + cRT | 0.3571 | 0.622 | .700/.699/.699 | .000/.000/.000 | .171/.149/.160 | .566/.573/.569 | 6053 / 90 / 385 / 4277 |

### Rare-class TP / FP / FN (pooled)

| Arm | `text` TP / FP / FN | `image` TP / FP / FN |
|---|---|---|
| A | 9 / 700 / 68 | 85 / 557 / 357 |
| B | 5 / 539 / 72 | 77 / 565 / 365 |
| E | 0 / 24 / 77 | 57 / 216 / 385 |
| F | 0 / 90 / 77 | 66 / 319 / 376 |

### Confusion matrices (rows = true not / `text` / `image` / multi; columns = predicted, same order)

```
A [[3965,389,241,1467],[33,9,4,31],[160,29,85,168],[1454,282,312,2176]]
B [[4032,285,232,1513],[36,5,8,28],[172,19,77,174],[1468,235,325,2196]]
E [[4385,11,102,1564],[43,0,3,31],[195,1,57,189],[1717,12,111,2384]]
F [[4236,53,143,1630],[43,0,5,29],[177,1,66,198],[1597,36,171,2420]]
```

Most `text` and `image` false positives are true `multi` or `not`. Most true `text` examples are predicted `not` or
`multi`.

### Per fold

| Fold | A macro-F1 | B macro-F1 | E macro-F1 | F macro-F1 | `text` TP/FP: A, B, E, F | `image` TP/FP: A, B, E, F |
|---|---|---|---|---|---|---|
| 0 | 0.332 | 0.328 | **0.376** | 0.366 | 4/354, 2/268, 0/5, 0/25 | 22/181, 17/161, 25/66, 25/101 |
| 1 | **0.347** | 0.343 | 0.338 | 0.341 | 0/81, 0/50, 0/10, 0/39 | 23/165, 24/222, 9/68, 12/98 |
| 2 | **0.364** | 0.363 | 0.360 | 0.363 | 5/265, 3/221, 0/9, 0/26 | 40/211, 36/182, 23/105, 29/149 |

- E's pooled lead comes entirely from fold 0 (+0.044 over A). In folds 1 and 2, A is ahead by 0.004 to 0.009.
- cRT changes macro-F1 by less than 0.01 in every fold:
  - B − A ranges from −0.004 to −0.002.
  - F − E ranges from −0.010 to +0.003.

### Paired contrasts

Method:
- Grouped bootstrap with B = 10,000 replicates and percentile 95% intervals.
- The unit is the fold-manifest duplicate group: 8,621 units, 705 of them with more than one example.
- An example's weight is the number of times its group was drawn.
- Seed 20261204.
- An ID-level bootstrap (seed 20261205) gives nearly identical intervals; it is in `results.json`.

| Contrast | Macro-F1 | `text` F1 | `image` F1 |
|---|---|---|---|
| E − A (CE vs LA) | +0.0090 [−0.0040, +0.0213] | **−0.0229 [−0.0399, −0.0081]** | +0.0026 [−0.0407, +0.0419] |
| B − A (cRT on LA) | −0.0038 [−0.0095, +0.0017] | −0.0068 [−0.0174, +0.0020] | −0.0148 [−0.0326, +0.0029] |
| F − E (cRT on CE) | −0.0016 [−0.0063, +0.0033] | 0.0000 [0, 0] | +0.0002 [−0.0161, +0.0183] |
| F − B | +0.0113 [−0.0011, +0.0233] | **−0.0161 [−0.0311, −0.0033]** | +0.0175 [−0.0240, +0.0566] |
| F − A | +0.0074 [−0.0050, +0.0191] | **−0.0229 [−0.0399, −0.0081]** | +0.0028 [−0.0367, +0.0399] |
| (F − E) − (B − A) | +0.0022 [−0.0048, +0.0095] | +0.0068 [−0.0020, +0.0174] | +0.0149 [−0.0081, +0.0391] |

- Only the `text` F1 losses of the CE arms relative to LA exclude 0.
- Those losses go from 9 correct `text` examples, at 1.3% precision, to 0.
- No macro-F1 contrast excludes 0.

### Flips (examples fixed, examples broken), by true class

| Transition | not | `text` | `image` | multi |
|---|---|---|---|---|
| A→E | 953, 533 | 0, 9 | 29, 57 | 872, 664 |
| A→B | 133, 66 | 1, 5 | 9, 17 | 97, 77 |
| E→F | 21, 170 | 0, 0 | 11, 2 | 110, 74 |
| B→F | 836, 632 | 0, 5 | 38, 49 | 883, 659 |
| A→F | 880, 609 | 0, 9 | 35, 54 | 896, 652 |

- cRT changes few predictions (A→B: 405 examples changed; E→F: 388).
- Changing the stage-1 loss changes about 3,100. That reshuffles `not` and `multi` and contributes nothing on `text`.

## 3. Representation analysis (linear probes; `analysis_probe/`)

Method:
- Features: frozen `z` (2048-d) from each stage-1 final checkpoint, saved by the cRT runs.
- Preprocessing: `StandardScaler` fitted on the fold's training portion.
- Probe: logistic regression with L2, C = 1, lbfgs and no class weight; one-vs-rest for `text` and for `image`.
- Fitted on the training portion, scored on the held-out fold.
- The settings are identical for both representations and were fixed in the protocol.
- AP and AUC don't depend on a threshold, so they measure ranking quality apart from prediction frequency.
- PR curves are in `pr_curves.png`.

### Pooled out-of-fold AP and AUC

Chance AP is the prevalence: `text` 77/10,805 = 0.0071; `image` 442/10,805 = 0.041.

| Scores from | `text` AP [CI] | `text` AUC | `image` AP [CI] | `image` AUC |
|---|---|---|---|---|
| probe on LA features | 0.0086 [0.0059, 0.0159] | 0.534 | 0.092 [0.060, 0.144] | 0.634 |
| probe on CE features | 0.0088 [0.0063, 0.0140] | 0.578 | 0.094 [0.062, 0.140] | 0.593 |
| arm A (LA head) | 0.0101 [0.0064, 0.0203] | 0.553 | 0.103 [0.070, 0.153] | 0.677 |
| arm B (LA + cRT) | 0.0092 | 0.527 | 0.085 | 0.640 |
| arm E (CE head) | 0.0095 | 0.554 | 0.111 [0.075, 0.160] | 0.689 |
| arm F (CE + cRT) | 0.0093 | 0.562 | 0.098 | 0.660 |

### Paired AP differences (grouped bootstrap, B = 10,000, seed 20261210 + class index)

| Difference | `text` AP | `image` AP |
|---|---|---|
| probe CE − probe LA | +0.0002 [−0.0067, +0.0046] | +0.0016 [−0.0187, +0.0223] |
| E − A | −0.0006 [−0.0097, +0.0037] | +0.0081 [−0.0100, +0.0265] |
| B − A (cRT on LA) | −0.0010 [−0.0034, +0.0023] | **−0.0176 [−0.0308, −0.0067]** |
| F − E (cRT on CE) | −0.0002 [−0.0027, +0.0029] | **−0.0130 [−0.0214, −0.0041]** |
| probe LA − arm A | −0.0015 [−0.0054, +0.0003] | **−0.0110 [−0.0176, −0.0038]** |
| probe CE − arm E | −0.0007 [−0.0040, +0.0026] | **−0.0175 [−0.0268, −0.0080]** |

### Per-fold probe AUC

| Target | Fold 0 (LA / CE) | Fold 1 (LA / CE) | Fold 2 (LA / CE) |
|---|---|---|---|
| `text` (25–26 held-out positives per fold) | 0.571 / 0.676 | 0.439 / 0.634 | 0.564 / 0.389 |
| `image` | 0.575 / 0.643 | 0.622 / 0.542 | 0.698 / 0.604 |

Neither representation wins consistently across folds.

### Reading

- **`text`:**
  - Neither frozen representation carries a linearly decodable `text` signal that generalizes; pooled AP is about
    1.2× chance on both.
  - The original heads are no better.
- **`image`:**
  - There is a weak signal, AP about 2.3× chance.
  - CE and LA features are indistinguishable.
  - cRT *lowers* `image` ranking quality on both representations, with intervals that exclude 0.
  - The retrained heads, like the linear probes, rank worse than the jointly trained original head. Retraining only
    the classifier on these features loses ranking information instead of recovering it.
- **Caveat:** the probe is linear and the cRT head is a 2-layer MLP, so the probes bound linear separability only.
  However, the protocol reads a failed cRT as not proving the representation is biased, and the probes show nothing
  for cRT to recover.

## 4. Selection and final stage on the official split (private test)

### Selection

`SELECTION.md` was written at 14:58:35Z, before any P14 private-test scoring.

- Pooled out-of-fold macro-F1: A 0.3496, B 0.3458, **E 0.3587**, F 0.3571. There was no tie at 3 decimals.
- E is a new configuration, so E and the LA baseline A were trained on the official split. Train is 10,805; the
  public test is for monitoring only; test is the full private test of 1,504.
- Seeds 42, 1 and 2; same fixed-20-epoch final-checkpoint stage 1.
- No cRT, because F was not selected.
- Each run was scored on the private test once; the entries are in `p12_srw/_private_test_log.md`.
- All 6 runs kept the epoch-20 checkpoint (`best.pt` epoch index 19, `history.json` with 20 entries).

### Private test per seed (`analysis_final/per_seed.csv`)

True counts: not 458, `text` 7, `image` 40, multi 999.

| Arm | Seed | Macro-F1 | Acc | `text` TP / FP | `image` P / R / F1 (TP / predicted) | Public-test macro-F1 (monitor) |
|---|---|---|---|---|---|---|
| A | 42 | 0.3583 | 0.604 | 0 / 115 | .071 / .350 / .118 (14 / 198) | 0.3595 |
| A | 1 | 0.3575 | 0.601 | 0 / 119 | .076 / .350 / .124 (14 / 185) | 0.3549 |
| A | 2 | 0.3410 | 0.611 | 0 / 46 | .025 / .125 / .042 (5 / 197) | 0.3563 |
| E | 42 | 0.3702 | 0.695 | 0 / 4 | .078 / .100 / .088 (4 / 51) | 0.3802 |
| E | 1 | 0.3702 | 0.700 | 0 / 1 | .097 / .075 / .085 (3 / 31) | 0.3571 |
| E | 2 | 0.3445 | 0.662 | 0 / 3 | .059 / .050 / .054 (2 / 34) | 0.3643 |
| **A mean** | | **0.3523** | 0.605 | | F1 0.095 | |
| **E mean** | | **0.3616** | 0.685 | | F1 0.076 | |

### Private-test confusion matrices (rows = true not / `text` / `image` / multi)

```
A s42 [[275,38,46,99],[6,0,0,1],[11,5,14,10],[169,72,138,620]]
A s1  [[274,39,35,110],[5,0,0,2],[9,4,14,13],[171,76,136,616]]
A s2  [[304,11,36,107],[6,0,0,1],[16,1,5,18],[199,34,156,610]]
E s42 [[333,1,14,110],[6,0,0,1],[22,0,4,14],[255,3,33,708]]
E s1  [[341,0,6,111],[6,0,0,1],[22,0,3,15],[267,1,22,709]]
E s2  [[330,0,5,123],[6,0,0,1],[22,0,2,16],[306,3,27,663]]
```

### E − A on the private test

The grouped bootstrap uses B = 10,000 and 1,225 private-test duplicate groups (101 with more than one example).
Seeds are averaged inside each replicate. Seed 20261206 for the grouped bootstrap, 20261207 for the ID-level one.

- **Per seed, macro-F1 E − A:** +0.012, +0.013, +0.004. All positive, but the 3 seeds share data and are not
  independent.

| Metric | E − A, grouped [CI] | E − A, ID-level [CI] |
|---|---|---|
| Macro-F1 | +0.0094 [−0.0087, +0.0263] | +0.0094 [−0.0060, +0.0248] |
| `text` F1 | 0 (0 in every run) | 0 |
| `image` F1 | −0.019 [−0.079, +0.038] | −0.019 [−0.069, +0.032] |

### Private-test caveats

- The private test was already inspected in Phases 10–13.
- It has 7 `text` examples, so `text` F1 there carries almost no information.
- The 3 seeds share data.
- The interval includes 0. E's higher mean is **not** a reliable improvement.
- E's private-test gain has the same structure as out of fold: higher accuracy and `not`/multi F1, fewer `text`/`image`
  predictions, and lower `image` recall.

## 5. Answers to the six questions

1. **Does cRT improve macro-F1 over CE?** No.
   - F − E = −0.0016, CI [−0.0063, +0.0033].
   - Per fold: −0.010, +0.003, +0.003.
   - On LA: B − A = −0.0038, CI [−0.0095, +0.0017].
2. **Does cRT improve `text` F1?** No.
   - On CE features, `text` F1 stays at 0: F predicts `text` 90 times with 0 correct, up from E's 24 predictions.
   - On LA features, `text` F1 falls from 0.023 to 0.016 (TP 9 → 5). The CI [−0.017, +0.002] includes 0.
   - The highest `text` recall of any arm is A's 11.7%, and it comes with 700 false positives (precision 1.3%).
     By the reading rule, that is not minority-class recognition.
3. **Does cRT work better on CE or LA features?** Neither.
   - The interaction (F − E) − (B − A) is +0.002 for macro-F1, CI [−0.005, +0.010]; +0.007 for `text` F1, CI
     [−0.002, +0.017]; and +0.015 for `image` F1, CI [−0.008, +0.039]. All include 0.
   - cRT does slightly less harm on CE features, but the difference is not distinguishable from 0.
   - Probes find no difference in linear separability between CE and LA features: `text` AP +0.0002 and `image` AP
     +0.0016, both CIs including 0.
4. **Are the gains discrimination or prediction frequency?** Prediction frequency.
   - Threshold-free AP shows no gain in ranking quality for any contrast. cRT significantly *lowers* `image` AP on
     both representations.
   - E's macro-F1 lead over A matches a large drop in rare-class predictions: `text` 709 → 24 and `image` 642 → 273.
     That trades `image` recall (0.192 → 0.129) for precision (0.132 → 0.209) and gains about 0.03 F1 on `not` and
     multi.
   - cRT shifts the prediction counts back toward the rare classes and the false positives rise with them; for
     example, F predicts `text` 90 times with 0 TP.
5. **Do the results generalize across folds and seeds?**
   - Across folds: E beats A only in fold 0 (+0.044); A is ahead in folds 1 and 2.
   - Across seeds: E − A is positive in all 3 private-test seeds (+0.004 to +0.013), but the pooled interval
     [−0.009, +0.026] includes 0 and the seeds share data.
   - cRT changes macro-F1 by less than 0.01 in every fold, in both directions.
   - No configuration generalizes as a reliable improvement.
6. **Is classifier-side rebalancing enough?** No.
   - Balanced resampling shows the head each `text` example about 175 times. The head fits them on the training side
     (loss about 0.03–0.10) but finds none in held-out data.
   - The frozen representations show no linearly decodable, generalizable `text` signal (AP about 1.2× chance), and
     retraining only the classifier lowers `image` ranking quality.
   - The bottleneck is the representation, plus too few `text` examples (51–52 per fold), not the classifier's prior.

## 6. Deviations and notes

- **Checkpoint selection differs from Phase 11.** Phase 11 used early stopping on the public test. P14 uses a fixed
  20-epoch budget with the final checkpoint (`train.checkpoint_selection=last`, a new trainer option).
  - Absolute numbers are therefore not directly comparable to Phase 11, P12 or P13.
  - P13 `A_f*`/`B_f*` and P12 `final_tau100_s*` were not reused.
- **Public test** stays as the `val` split, for per-epoch monitoring only. It is reported above for transparency and
  was not used for any choice.
- **No UMAP or t-SNE**, as pre-registered; the probes answer the question directly.
- **Uncommitted code changes** (nothing committed):
  - `src/vimmsd/training/trainer.py`: `checkpoint_selection` and its validation.
  - `configs/base.yaml`: `checkpoint_selection: best` default, so earlier behavior is unchanged.
  - `tests/test_tracking.py`: 2 new tests; 56 tests pass in the suites run.
  - New files: `configs/experiments/p14_ce_crt_{folds,final}.yaml` and `scripts/analysis/p14/`.
  - Snapshots in `_provenance/` (`working_tree.diff`, `untracked_sha256.txt`, `scripts_p14/`).
- **`reports/results/results.md`** has rows appended automatically by the real runs. The smoke-test rows were removed
  again.
- **Selection was mechanical.** E was selected by the pre-registered rule even though its lead's CI includes 0 and its
  `text` F1 is 0. The final stage ran because the protocol requires it when a new configuration wins, not because the
  evidence favored E.
- **Probe AP is pooled** over three separately fitted probes; per-fold values are reported.
- **`text` sample size:** with 25–26 held-out `text` examples per fold, `text` metrics are noisy everywhere.

## 7. Artifacts

All paths are under `data/server/outputs/p14_ce_crt/`.

| What | Path |
|---|---|
| Stage-1 fold runs (config, history, `best.pt` = final epoch, `last.pt`, oof/val predictions, metrics, `exposure.json`, `sampling.json`) | `A_f{0,1,2}_s42/`, `E_f{0,1,2}_s42/` |
| cRT runs (`crt_meta.json` with checks, sampling, determinism and loss per pass; `loss_curve.csv`; `head.pt`; `features.pt`; ID-keyed oof/val predictions) | `B_f{0,1,2}_s42/`, `F_f{0,1,2}_s42/` |
| Stage-1 integrity checks | `_checks/stage1_checks.json` |
| Out-of-fold analysis (pooled, per fold, contrasts, flips, all-arm predictions, loss curves) | `analysis_folds/` |
| Probes (per fold, pooled, bootstrap, PR curves, out-of-fold scores) | `analysis_probe/` |
| Selection record | `SELECTION.md` |
| Final runs (private test: `test_predictions.csv`, `test_metrics.json`) | `final_{A,E}_s{42,1,2}/` |
| Final analysis | `analysis_final/results.json`, `per_seed.csv` |
| Logs | `stage1_folds.log`, `crt_folds.log`, `analyze_folds.log`, `probe.log`, `stage1_final.log`, `analyze_final.log`, `run_folds_all.log` |
| Provenance (commit, diff, script and config snapshots, fold manifest and SHA, protocol SHA history, launch times, private-test log copy) | `_provenance/` |
| Smoke test | `data/server/outputs/p14_ce_crt_smoke/` |

## 8. Reproduction

Run from the repo root with `VIMMSD_ENV=server` and `PY=/home/tltest/.conda/envs/tlenv-sarcasm/bin/python`.
`train.num_workers=0` is set in the plans.

```bash
bash scripts/analysis/p14/smoke.sh                     # smoke test (separate output dir)
$PY scripts/analysis/p14/verify_stage1.py              # config / loss / sampler / split checks
bash scripts/analysis/p14/run_folds_all.sh             # = the two lines below, then analyze + probe
#   $PY scripts/run_experiments.py --plan configs/experiments/p14_ce_crt_folds.yaml --gpu-ids 0
#   bash scripts/analysis/p14/run_crt_folds.sh         # cRT B (on A_f*) and F (on E_f*), waits for stage-1 predictions
$PY scripts/analysis/p14/analyze.py folds              # -> analysis_folds/
$PY scripts/analysis/p14/probe.py                      # -> analysis_probe/
# final stage (scores the private test once per run; already done, do not repeat for tuning)
$PY scripts/run_experiments.py --plan configs/experiments/p14_ce_crt_final.yaml --gpu-ids 0
O=data/server/outputs/p14_ce_crt
$PY scripts/analysis/p14/analyze.py final --arms "A=$O/final_A_s{seed}" "E=$O/final_E_s{seed}"
```

Timing on the RTX 5070, which was shared:
- Fold stage 1: about 21 min per run.
- cRT: a few minutes per run.
- Official-split final run: about 28 min each.
