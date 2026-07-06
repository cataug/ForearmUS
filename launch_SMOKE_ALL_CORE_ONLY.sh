#!/usr/bin/env bash
set -euo pipefail

cd /home/tahiti/uzi
source /home/tahiti/Malashin_Projects/.venv_a100/bin/activate

export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_CORETYPE=CORE2
export ATEN_CPU_CAPABILITY=default

LOG_DIR="/home/tahiti/uzi/logs_runs"
mkdir -p "$LOG_DIR"

python /home/tahiti/uzi/run_uzi_experiments.py \
  --work /home/tahiti/uzi \
  --images /home/tahiti/uzi/coco_data/images \
  --coco /home/tahiti/uzi/coco_data/result.json \
  --out /home/tahiti/uzi/runs_SMOKE_ALL_core_fixed \
  --models tinyunet,tinyunet_big,unet_resnet34,segformer_b0,segformer_b1,dinov2_small,dinov2_base,clipseg_zero,adv_tinyunet,temporal_tinyunet,mask_refiner,bbox_oracle \
  --label-mode all7 \
  --split series \
  --max-images 30 \
  --img-size 256 \
  --epochs 1 \
  --batch 2 \
  --workers 0 \
  --device cuda \
  --amp \
  --freeze-backbone \
  --loss bce_dice_boundary \
  --adv-lambda 0.02 \
  --temporal-lambda 0.2 \
  --preview-n 4 \
  2>&1 | tee "$LOG_DIR/SMOKE_ALL_core_fixed.log"

cat /home/tahiti/uzi/runs_SMOKE_ALL_core_fixed/summary_running.csv
