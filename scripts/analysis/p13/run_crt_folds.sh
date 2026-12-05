#!/usr/bin/env bash
# P13 stage 2 on the folds: B = cRT on A's best.pt, D = cRT on C's best.pt (identical cRT settings, seed 42).
set -euo pipefail
cd /home/tltest/Multimodal_Sarcasm_Detection
export VIMMSD_ENV=server
PY=/home/tltest/.conda/envs/tlenv-sarcasm/bin/python
OUT=data/server/outputs/p13_la_cw_crt
for f in 0 1 2; do
  for pair in "C D" "A B"; do
    set -- $pair
    src=$OUT/${1}_f${f}_s42; dst=$OUT/${2}_f${f}_s42
    [ -f $dst/oof_predictions.csv ] && { echo "skip $dst"; continue; }
    until [ -f $src/oof_predictions.csv ] && [ -f $src/val_predictions.csv ]; do sleep 60; done   # stage 1 finished
    mkdir -p $dst
    $PY scripts/analysis/p13/crt.py --run-dir $src --out-dir $dst --eval-split oof \
        --lr 5e-4 --weight-decay 0.05 --batch-size 16 --budget-passes 5 --warmup-ratio 0.1 > $dst/crt.log 2>&1
    echo "$(date -u +%FT%TZ) $dst done"
  done
done
