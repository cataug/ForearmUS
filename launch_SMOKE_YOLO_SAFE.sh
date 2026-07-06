#!/usr/bin/env bash
set +e

cd /home/tahiti/uzi
source /home/tahiti/Malashin_Projects/.venv_a100/bin/activate

export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_CORETYPE=CORE2
export ATEN_CPU_CAPABILITY=default
export OPENCV_OPENCL_RUNTIME=disabled

LOG_DIR="/home/tahiti/uzi/logs_runs"
mkdir -p "$LOG_DIR"

python /home/tahiti/uzi/run_uzi_experiments.py \
  --work /home/tahiti/uzi \
  --images /home/tahiti/uzi/coco_data/images \
  --coco /home/tahiti/uzi/coco_data/result.json \
  --out /home/tahiti/uzi/runs_SMOKE_YOLO_SAFE \
  --models yolo11n \
  --label-mode all7 \
  --split series \
  --max-images 30 \
  --img-size 256 \
  --epochs 1 \
  --batch 2 \
  --workers 0 \
  --device cuda \
  --preview-n 4 \
  2>&1 | tee "$LOG_DIR/SMOKE_YOLO_SAFE.log"

STATUS=${PIPESTATUS[0]}
echo "YOLO_STATUS=$STATUS"

if [ "$STATUS" -ne 0 ]; then
  echo "YOLO crashed; core benchmark is still valid. Keep YOLO as optional failed baseline."
fi

exit 0
