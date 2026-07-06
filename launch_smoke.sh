#!/usr/bin/env bash
set -euo pipefail

cd /home/tahiti/uzi

# Ничего не ставим. Только активируем среду, если она уже есть.
if [ -f /home/tahiti/uzi/env_uzi.sh ]; then
  source /home/tahiti/uzi/env_uzi.sh
elif [ -d /home/tahiti/Malashin_Projects/.venv_a100 ]; then
  source /home/tahiti/Malashin_Projects/.venv_a100/bin/activate
fi

python /home/tahiti/uzi/run_uzi_experiments.py \
  --work /home/tahiti/uzi \
  --images /home/tahiti/uzi/coco_data/images \
  --coco /home/tahiti/uzi/coco_data/result.json \
  --out /home/tahiti/uzi/runs_seg_smoke \
  --suite smoke \
  --label-mode all7 \
  --split series \
  --max-images 10 \
  --img-size 256 \
  --epochs 1 \
  --batch 2 \
  --workers 0 \
  --device cuda \
  --freeze-backbone \
  --preview-n 4
