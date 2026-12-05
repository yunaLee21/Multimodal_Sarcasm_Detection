#!/usr/bin/env bash
# P13 final: D = cRT on final_C_s{seed}/best.pt, official split, scored on the private test (once per seed).
set -euo pipefail
cd /home/tltest/Multimodal_Sarcasm_Detection
export VIMMSD_ENV=server
PY=/home/tltest/.conda/envs/tlenv-sarcasm/bin/python
OUT=data/server/outputs/p13_la_cw_crt
for s in 42 1 2; do
  src=$OUT/final_C_s$s; dst=$OUT/final_D_s$s
  [ -f $dst/test_predictions.csv ] && { echo "skip $dst"; continue; }
  until [ -f $src/val_predictions.csv ]; do sleep 60; done
  mkdir -p $dst
  $PY scripts/analysis/p13/crt.py --run-dir $src --out-dir $dst --eval-split test \
      --lr 5e-4 --weight-decay 0.05 --batch-size 16 --budget-passes 5 --warmup-ratio 0.1 > $dst/crt.log 2>&1
  echo "$(date -u +%FT%TZ) $dst done (private test scored)"
done
