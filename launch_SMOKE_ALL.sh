#!/usr/bin/env bash
set -euo pipefail

cd /home/tahiti/uzi
source /home/tahiti/Malashin_Projects/.venv_a100/bin/activate

export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

LOG_DIR="/home/tahiti/uzi/logs_runs"
mkdir -p "$LOG_DIR"

echo "=== ENV CHECK ==="
which python
python - <<'PY'
import torch, numpy, cv2, transformers, timm, PIL
print("torch", torch.__version__, torch.version.cuda, torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
print("numpy", numpy.__version__)
print("cv2", cv2.__version__)
print("transformers", transformers.__version__)
print("timm", timm.__version__)
print("pillow", PIL.__version__)
PY

echo
echo "=== FULL SMOKE: TORCH/HF/GEN METHODS ==="

python /home/tahiti/uzi/run_uzi_experiments.py \
  --work /home/tahiti/uzi \
  --images /home/tahiti/uzi/coco_data/images \
  --coco /home/tahiti/uzi/coco_data/result.json \
  --out /home/tahiti/uzi/runs_SMOKE_ALL_core \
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
  2>&1 | tee "$LOG_DIR/SMOKE_ALL_core.log"

echo
echo "=== FULL SMOKE: YOLO METHODS ==="

python /home/tahiti/uzi/run_uzi_experiments.py \
  --work /home/tahiti/uzi \
  --images /home/tahiti/uzi/coco_data/images \
  --coco /home/tahiti/uzi/coco_data/result.json \
  --out /home/tahiti/uzi/runs_SMOKE_ALL_yolo \
  --models yolo11n,yolo11s,yolov8n,yolov8s \
  --label-mode all7 \
  --split series \
  --max-images 30 \
  --img-size 256 \
  --epochs 1 \
  --batch 2 \
  --workers 0 \
  --device cuda \
  --preview-n 4 \
  2>&1 | tee "$LOG_DIR/SMOKE_ALL_yolo.log"

echo
echo "=== COLLECT SMOKE RESULTS ==="

python - <<'PY'
from pathlib import Path
import pandas as pd

roots = [
    Path("/home/tahiti/uzi/runs_SMOKE_ALL_core"),
    Path("/home/tahiti/uzi/runs_SMOKE_ALL_yolo"),
]

rows = []
for root in roots:
    for f in root.rglob("summary_*.csv"):
        try:
            df = pd.read_csv(f)
            df["source_file"] = str(f)
            rows.append(df)
        except Exception as e:
            print("skip", f, e)

out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
out_path = Path("/home/tahiti/uzi/SMOKE_ALL_RESULTS.csv")
out.to_csv(out_path, index=False)

print("saved:", out_path)
if len(out):
    cols = [c for c in ["model", "status", "dice_macro", "iou_macro", "error", "source_file"] if c in out.columns]
    print(out[cols].to_string(index=False))
PY

echo
echo "=== DONE SMOKE ALL ==="
echo "Results:"
echo "  /home/tahiti/uzi/SMOKE_ALL_RESULTS.csv"
echo "Logs:"
echo "  $LOG_DIR/SMOKE_ALL_core.log"
echo "  $LOG_DIR/SMOKE_ALL_yolo.log"
