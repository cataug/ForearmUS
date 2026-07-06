#!/usr/bin/env bash
set -uo pipefail

cd /home/tahiti/uzi
source /home/tahiti/Malashin_Projects/.venv_a100/bin/activate

# ============================================================
# SAFE RESOURCE LIMITS
# Текущий чужой прогон держит ~21GB VRAM.
# Этот раннер стартует новый UZI job только если есть запас.
# ============================================================

export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=0

# CPU бережем, потому что уже active~24/load~24.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-2}"

# Защита от странных native-инструкций на виртуальном CPU.
export OPENBLAS_CORETYPE=CORE2
export ATEN_CPU_CAPABILITY=default
export OPENCV_OPENCL_RUNTIME=disabled

WORK="/home/tahiti/uzi"
LOG_DIR="$WORK/logs_runs"
OUT_ROOT="$WORK/runs_FULL_SIDELOAD_SAFE"
LOCKDIR="/tmp/uzi_sideload_launch_lock"

mkdir -p "$LOG_DIR" "$OUT_ROOT"

# Можно менять перед запуском:
#   UZI_MAX_VRAM_USED_MB=34000 UZI_MIN_RAM_AVAIL_MB=10000 BATCH_MAIN=3 bash ...
MAX_VRAM_USED_MB="${UZI_MAX_VRAM_USED_MB:-31000}"   # стартуем job, если занято меньше этого
MIN_RAM_AVAIL_MB="${UZI_MIN_RAM_AVAIL_MB:-12000}"  # оставляем минимум RAM
MAX_LOAD_1M="${UZI_MAX_LOAD_1M:-38.0}"             # при load выше ждем
START_STAGGER_SEC="${UZI_START_STAGGER_SEC:-75}"   # пауза после запуска job
BATCH_MAIN="${BATCH_MAIN:-2}"
BATCH_SMALL="${BATCH_SMALL:-2}"
WORKERS="${UZI_WORKERS:-0}"

echo "============================================================"
echo "UZI FULL SIDELOAD SAFE"
echo "time=$(date '+%F %T')"
echo "MAX_VRAM_USED_MB=$MAX_VRAM_USED_MB"
echo "MIN_RAM_AVAIL_MB=$MIN_RAM_AVAIL_MB"
echo "MAX_LOAD_1M=$MAX_LOAD_1M"
echo "BATCH_MAIN=$BATCH_MAIN"
echo "WORKERS=$WORKERS"
echo "OUT_ROOT=$OUT_ROOT"
echo "============================================================"

python - <<'PY'
import torch, numpy, cv2, transformers, timm, PIL
print("python env ok")
print("torch", torch.__version__, torch.version.cuda, torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
print("numpy", numpy.__version__)
print("cv2", cv2.__version__)
print("transformers", transformers.__version__)
print("timm", timm.__version__)
print("pillow", PIL.__version__)
assert torch.cuda.is_available(), "CUDA is not available"
PY

# ============================================================
# Small auto-patch: CLIPSeg 224 fix + YOLO safer flags if exact blocks exist.
# Не критично, если уже патчено.
# ============================================================

python - <<'PY'
from pathlib import Path

p = Path("/home/tahiti/uzi/run_uzi_experiments.py")
s = p.read_text(encoding="utf-8")
orig = s

old = '''        inputs = processor(text=prompts, images=[image_pil] * len(prompts), padding=True, return_tensors="pt").to(device)
        out = model(**inputs)'''

new = '''        inputs = processor(text=prompts, images=[image_pil] * len(prompts), padding=True, return_tensors="pt").to(device)

        # CLIPSeg checkpoint expects 224x224 visual input in this env.
        if "pixel_values" in inputs and tuple(inputs["pixel_values"].shape[-2:]) != (224, 224):
            inputs["pixel_values"] = F.interpolate(
                inputs["pixel_values"].float(),
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
            )

        try:
            out = model(**inputs, interpolate_pos_encoding=True)
        except TypeError:
            out = model(**inputs)'''

if old in s:
    s = s.replace(old, new)

old_yolo = '''        patience=max(2, args.epochs),
        verbose=True,
    )'''

new_yolo = '''        patience=max(2, args.epochs),
        verbose=True,

        # safer on old/virtual CPUs
        amp=False,
        plots=False,
        cache=False,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.0,
        fliplr=0.0,
        flipud=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
    )'''

if old_yolo in s:
    s = s.replace(old_yolo, new_yolo)

if s != orig:
    p.write_text(s, encoding="utf-8")
    print("run_uzi_experiments.py patched")
else:
    print("run_uzi_experiments.py already patched or exact patch blocks not found")
PY

python -m py_compile /home/tahiti/uzi/run_uzi_experiments.py || exit 1

# ============================================================
# Resource gate
# ============================================================

get_vram_used() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | awk '{print int($1)}'
}

get_ram_avail() {
  free -m | awk '/Mem:/ {print int($7)}'
}

get_load1() {
  awk '{print $1}' /proc/loadavg
}

wait_resources() {
  local label="$1"

  while true; do
    local vram ram load1 gpuutil
    vram="$(get_vram_used)"
    ram="$(get_ram_avail)"
    load1="$(get_load1)"
    gpuutil="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | awk '{print int($1)}')"

    local ok
    ok="$(awk -v v="$vram" -v mv="$MAX_VRAM_USED_MB" \
              -v r="$ram" -v mr="$MIN_RAM_AVAIL_MB" \
              -v l="$load1" -v ml="$MAX_LOAD_1M" \
              'BEGIN{print (v<=mv && r>=mr && l<=ml) ? 1 : 0}')"

    echo "[$(date '+%F %T')] gate=$label gpu=${gpuutil}% vram=${vram}/40960MiB ram_avail=${ram}MiB load=${load1} ok=${ok}"

    if [ "$ok" = "1" ]; then
      break
    fi

    sleep 60
  done
}

acquire_lock() {
  while ! mkdir "$LOCKDIR" 2>/dev/null; do
    sleep 10
  done
}

release_lock() {
  rmdir "$LOCKDIR" 2>/dev/null || true
}

run_job() {
  local name="$1"
  local models="$2"
  local label_mode="$3"
  local split="$4"
  local img_size="$5"
  local epochs="$6"
  local batch="$7"
  local loss="$8"
  local extra="${9:-}"

  local out="$OUT_ROOT/$name"
  local log="$LOG_DIR/${name}.log"
  mkdir -p "$out"

  acquire_lock
  wait_resources "$name"

  echo
  echo "============================================================"
  echo "START JOB: $name"
  echo "time=$(date '+%F %T')"
  echo "models=$models"
  echo "label_mode=$label_mode split=$split img_size=$img_size epochs=$epochs batch=$batch loss=$loss"
  echo "out=$out"
  echo "log=$log"
  echo "============================================================"

  # стартуем процесс, держим lock еще START_STAGGER_SEC, чтобы вторая lane не стартанула ровно одновременно
  python /home/tahiti/uzi/run_uzi_experiments.py \
    --work /home/tahiti/uzi \
    --images /home/tahiti/uzi/coco_data/images \
    --coco /home/tahiti/uzi/coco_data/result.json \
    --out "$out" \
    --models "$models" \
    --label-mode "$label_mode" \
    --split "$split" \
    --img-size "$img_size" \
    --epochs "$epochs" \
    --batch "$batch" \
    --workers "$WORKERS" \
    --device cuda \
    --amp \
    --freeze-backbone \
    --loss "$loss" \
    --adv-lambda 0.02 \
    --temporal-lambda 0.2 \
    --preview-n 8 \
    $extra \
    > >(tee "$log") 2>&1 &

  local pid=$!
  echo "PID=$pid for $name"
  sleep "$START_STAGGER_SEC"
  release_lock

  wait "$pid"
  local status=$?

  echo "END JOB: $name status=$status time=$(date '+%F %T')" | tee -a "$log"
  echo "$name,$status,$log" >> "$OUT_ROOT/_job_status.csv"

  return 0
}

run_yolo_one() {
  local model="$1"
  local label_mode="$2"
  local split="$3"

  local name="YOLO_${model}_${label_mode}_${split}"
  local out="$OUT_ROOT/$name"
  local log="$LOG_DIR/${name}.log"
  mkdir -p "$out"

  acquire_lock
  wait_resources "$name"

  echo
  echo "============================================================"
  echo "START YOLO: $name"
  echo "YOLO may SIGILL on this virtual CPU; this will not stop full results."
  echo "============================================================"

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python /home/tahiti/uzi/run_uzi_experiments.py \
    --work /home/tahiti/uzi \
    --images /home/tahiti/uzi/coco_data/images \
    --coco /home/tahiti/uzi/coco_data/result.json \
    --out "$out" \
    --models "$model" \
    --label-mode "$label_mode" \
    --split "$split" \
    --img-size 512 \
    --epochs 40 \
    --batch 4 \
    --workers 0 \
    --device cuda \
    --preview-n 8 \
    > >(tee "$log") 2>&1 &

  local pid=$!
  echo "PID=$pid for $name"
  sleep "$START_STAGGER_SEC"
  release_lock

  wait "$pid"
  local status=$?

  echo "END YOLO: $name status=$status time=$(date '+%F %T')" | tee -a "$log"
  echo "$name,$status,$log" >> "$OUT_ROOT/_job_status.csv"

  return 0
}

collect_results() {
  python - <<'PY'
from pathlib import Path
import pandas as pd

root = Path("/home/tahiti/uzi/runs_FULL_SIDELOAD_SAFE")
rows = []

for f in list(root.rglob("summary_*.csv")) + list(root.rglob("test_metrics.csv")):
    try:
        df = pd.read_csv(f)
        df["source_file"] = str(f)
        df["run_group"] = f.parts[-2]
        rows.append(df)
    except Exception as e:
        print("skip", f, e)

out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
out_path = Path("/home/tahiti/uzi/FULL_SIDELOAD_SAFE_RESULTS.csv")
out.to_csv(out_path, index=False)

print("saved:", out_path)
print("rows:", len(out))

if len(out):
    cols = [c for c in [
        "run_group", "model", "status", "label_mode", "split",
        "img_size", "epochs", "dice_macro", "iou_macro", "error", "source_file"
    ] if c in out.columns]
    x = out[cols].copy()
    if "dice_macro" in x.columns:
        x = x.sort_values("dice_macro", ascending=False)
    print(x.head(100).to_string(index=False))
PY
}

# ============================================================
# MODEL SETS
# ============================================================

MAIN_MODELS="tinyunet,tinyunet_big,unet_resnet34,segformer_b0,segformer_b1,dinov2_small,dinov2_base,clipseg_zero,adv_tinyunet,temporal_tinyunet,mask_refiner,bbox_oracle"
FAST_MODELS="tinyunet,segformer_b0,dinov2_small,adv_tinyunet,temporal_tinyunet,mask_refiner,bbox_oracle"
LOSS_MODELS="tinyunet,segformer_b0,adv_tinyunet,mask_refiner,bbox_oracle"

echo "job,status,log" > "$OUT_ROOT/_job_status.csv"

# ============================================================
# TWO PARALLEL SAFE LANES, NO YOLO FIRST
# ============================================================

lane_a() {
  run_job "all7_series_main" "$MAIN_MODELS" "all7" "series" 512 25 "$BATCH_MAIN" "bce_dice_boundary"
  run_job "muscles4_series_main" "$MAIN_MODELS" "muscles4" "series" 512 25 "$BATCH_MAIN" "bce_dice_boundary"
  run_job "muscle_union_series_main" "$MAIN_MODELS" "muscle_union" "series" 512 25 "$BATCH_MAIN" "bce_dice_boundary"

  run_job "ablation_res_256" "$FAST_MODELS" "all7" "series" 256 15 "$BATCH_MAIN" "bce_dice_boundary"
  run_job "ablation_res_512" "$FAST_MODELS" "all7" "series" 512 15 "$BATCH_MAIN" "bce_dice_boundary"

  run_job "ablation_lowdata_N50" "$FAST_MODELS" "all7" "series" 512 15 "$BATCH_SMALL" "bce_dice_boundary" "--max-images 50"
  run_job "ablation_lowdata_N100" "$FAST_MODELS" "all7" "series" 512 15 "$BATCH_SMALL" "bce_dice_boundary" "--max-images 100"
}

lane_b() {
  sleep 120

  run_job "all7_pseudoperson_main" "$MAIN_MODELS" "all7" "pseudo_person" 512 25 "$BATCH_MAIN" "bce_dice_boundary"
  run_job "muscles4_pseudoperson_main" "$MAIN_MODELS" "muscles4" "pseudo_person" 512 25 "$BATCH_MAIN" "bce_dice_boundary"
  run_job "muscle_union_pseudoperson_main" "$MAIN_MODELS" "muscle_union" "pseudo_person" 512 25 "$BATCH_MAIN" "bce_dice_boundary"

  run_job "ablation_res_768" "$FAST_MODELS" "all7" "series" 768 15 1 "bce_dice_boundary"

  run_job "ablation_loss_bce_dice" "$LOSS_MODELS" "all7" "series" 512 15 "$BATCH_MAIN" "bce_dice"
  run_job "ablation_loss_boundary" "$LOSS_MODELS" "all7" "series" 512 15 "$BATCH_MAIN" "bce_dice_boundary"
  run_job "ablation_loss_focal_boundary" "$LOSS_MODELS" "all7" "series" 512 15 "$BATCH_MAIN" "bce_dice_focal_boundary"

  run_job "ablation_lowdata_N250" "$FAST_MODELS" "all7" "series" 512 15 "$BATCH_SMALL" "bce_dice_boundary" "--max-images 250"
  run_job "ablation_lowdata_N500" "$FAST_MODELS" "all7" "series" 512 15 "$BATCH_SMALL" "bce_dice_boundary" "--max-images 500"
}

echo
echo "============================================================"
echo "STARTING CORE LANES"
echo "============================================================"

lane_a &
PID_A=$!

lane_b &
PID_B=$!

wait "$PID_A"
wait "$PID_B"

echo
echo "============================================================"
echo "CORE FULL DONE. COLLECTING CORE RESULTS."
echo "============================================================"

collect_results

echo
echo "============================================================"
echo "STARTING YOLO AFTER CORE"
echo "============================================================"

# YOLO отдельно и по одному, чтобы SIGILL не убил весь full.
for LM in all7 muscles4 muscle_union; do
  for SPL in series pseudo_person; do
    run_yolo_one "yolo11n" "$LM" "$SPL"
    run_yolo_one "yolo11s" "$LM" "$SPL"
    run_yolo_one "yolov8n" "$LM" "$SPL"
    run_yolo_one "yolov8s" "$LM" "$SPL"
  done
done

echo
echo "============================================================"
echo "FINAL COLLECT"
echo "============================================================"

collect_results

echo
echo "DONE."
echo "Results:"
echo "  /home/tahiti/uzi/FULL_SIDELOAD_SAFE_RESULTS.csv"
echo "Status:"
echo "  /home/tahiti/uzi/runs_FULL_SIDELOAD_SAFE/_job_status.csv"
echo "Logs:"
echo "  /home/tahiti/uzi/logs_runs/"
