#!/usr/bin/env bash
# P13 smoke test: 20-step stage 1 (arm C, fold 0) + oof/val eval + 60-step cRT, into a separate output dir.
set -euo pipefail
cd /home/tltest/Multimodal_Sarcasm_Detection
export VIMMSD_ENV=server
PY=/home/tltest/.conda/envs/tlenv-sarcasm/bin/python
OUT=data/server/outputs/p13_la_cw_crt_smoke
CFG=configs/fusion_cross_attn_frozen_logit_adjustment.yaml
mapfile -t BASE < <(sed -n '/^overrides:/,/^evaluate:/p' configs/experiments/p13_la_cw_crt_folds.yaml | grep '^  - ' \
  | sed 's/^  - //; s/ *#.*//' | sed "s#paths.server.output_dir=.*#paths.server.output_dir=$OUT#")
OV=("${BASE[@]}" data.fold.index=0 loss.class_weight=sqrt_inverse seed=42 name=C_f0_smoke train.epochs=1 train.steps_per_epoch=20)
mkdir -p $OUT
rm -rf $OUT/C_f0_smoke $OUT/D_f0_smoke
$PY scripts/train.py --config $CFG --override "${OV[@]}" --note "p13 smoke"
$PY scripts/evaluate.py --config $CFG --split oof --override "${OV[@]}"
$PY scripts/evaluate.py --config $CFG --split val --override "${OV[@]}"
$PY scripts/analysis/p13/crt.py --run-dir $OUT/C_f0_smoke --out-dir $OUT/D_f0_smoke --eval-split oof --max-steps 60
