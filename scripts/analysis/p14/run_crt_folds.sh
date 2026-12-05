#!/usr/bin/env bash
# P14 stage 2 on the folds: B = cRT on A's final checkpoint, F = cRT on E's (identical cRT settings, seed 42).
# Waits for each stage-1 run to finish (oof + val predictions written), so it can run alongside the stage-1 plan.
set -euo pipefail
cd /home/tltest/Multimodal_Sarcasm_Detection
export VIMMSD_ENV=server
PY=/home/tltest/.conda/envs/tlenv-sarcasm/bin/python
OUT=data/server/outputs/p14_ce_crt
for f in 0 1 2; do
  for pair in "A B" "E F"; do
    set -- $pair
    src=$OUT/${1}_f${f}_s42; dst=$OUT/${2}_f${f}_s42
    [ -f $dst/oof_predictions.csv ] && { echo "skip $dst"; continue; }
    until [ -f $src/oof_predictions.csv ] && [ -f $src/val_predictions.csv ]; do sleep 60; done
    mkdir -p $dst
    $PY scripts/analysis/p14/crt.py --run-dir $src --out-dir $dst --eval-split oof --save-features \
        --lr 5e-4 --weight-decay 0.05 --batch-size 16 --budget-passes 5 --warmup-ratio 0.1 > $dst/crt.log 2>&1
    echo "$(date -u +%FT%TZ) $dst done"
  done
done
