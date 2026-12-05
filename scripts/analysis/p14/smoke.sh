#!/usr/bin/env bash
# P14 smoke test (fold 0, separate output dir): 2-epoch x 20-step stage 1 for A (LA) and E (CE) with the fixed-budget
# final-checkpoint rule, oof/val evaluation, 60-step cRT (B, F) with feature saving, probes and the fold analysis
# (one fold, 200 bootstrap replicates). Checks are asserted inside the scripts; see smoke_checks.json.
set -euo pipefail
cd /home/tltest/Multimodal_Sarcasm_Detection
export VIMMSD_ENV=server
PY=/home/tltest/.conda/envs/tlenv-sarcasm/bin/python
OUT=data/server/outputs/p14_ce_crt_smoke
CFG=configs/fusion_cross_attn_frozen_logit_adjustment.yaml
mapfile -t BASE < <(sed -n '/^overrides:/,/^evaluate:/p' configs/experiments/p14_ce_crt_folds.yaml | grep '^  - ' \
  | sed 's/^  - //; s/ *#.*//' | sed "s#paths.server.output_dir=.*#paths.server.output_dir=$OUT#")
mkdir -p $OUT
for pair in "A logit_adjustment B" "E ce F"; do
  set -- $pair
  rm -rf $OUT/${1}_f0_smoke $OUT/${3}_f0_smoke
  OV=("${BASE[@]}" data.fold.index=0 loss.name=$2 seed=42 name=${1}_f0_smoke train.epochs=2 train.steps_per_epoch=20)
  $PY scripts/train.py --config $CFG --override "${OV[@]}" --note "p14 smoke"
  $PY scripts/evaluate.py --config $CFG --split oof --override "${OV[@]}"
  $PY scripts/evaluate.py --config $CFG --split val --override "${OV[@]}"
  $PY scripts/analysis/p14/crt.py --run-dir $OUT/${1}_f0_smoke --out-dir $OUT/${3}_f0_smoke --eval-split oof \
      --lr 5e-4 --weight-decay 0.05 --batch-size 16 --budget-passes 5 --warmup-ratio 0.1 --max-steps 60 --save-features
done
$PY scripts/analysis/p14/analyze.py folds --out-root $OUT --folds 0 --n-boot 200 \
    --arms A=A_f{f}_smoke B=B_f{f}_smoke E=E_f{f}_smoke F=F_f{f}_smoke
$PY scripts/analysis/p14/probe.py --out-root $OUT --folds 0 --n-boot 200 \
    --reps LA=B_f{f}_smoke CE=F_f{f}_smoke --arms A=A_f{f}_smoke B=B_f{f}_smoke E=E_f{f}_smoke F=F_f{f}_smoke
