#!/usr/bin/env bash
# P14 fold stage, end to end: stage-1 plan (A, E) with cRT (B, F) alongside, then the OOF analysis and the probes.
set -uo pipefail
cd /home/tltest/Multimodal_Sarcasm_Detection
export VIMMSD_ENV=server
PY=/home/tltest/.conda/envs/tlenv-sarcasm/bin/python
OUT=data/server/outputs/p14_ce_crt
$PY scripts/run_experiments.py --plan configs/experiments/p14_ce_crt_folds.yaml --gpu-ids 0 > $OUT/stage1_folds.log 2>&1 &
S1=$!
bash scripts/analysis/p14/run_crt_folds.sh > $OUT/crt_folds.log 2>&1
CRT=$?
wait $S1; echo "stage1 exit $? crt exit $CRT"
[ $CRT -eq 0 ] || exit 1
$PY scripts/analysis/p14/analyze.py folds > $OUT/analyze_folds.log 2>&1 && echo "analyze ok"
$PY scripts/analysis/p14/probe.py > $OUT/probe.log 2>&1 && echo "probe ok"
