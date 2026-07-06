#!/usr/bin/env bash
set -u

WORK=/home/tahiti/uzi
VENV="$WORK/.venv_uzi"
MODELS="$WORK/models"
HF_LOCAL="$MODELS/hf"
YOLO_DIR="$MODELS/yolo"
REPOS="$WORK/repos"
LOGS="$WORK/logs_download"

MODE="${1:-core}"   # core | full

mkdir -p "$WORK" "$MODELS" "$HF_LOCAL" "$YOLO_DIR" "$REPOS" "$LOGS"

echo "=== UZI MODEL DOWNLOAD ==="
echo "WORK=$WORK"
echo "MODE=$MODE"
echo

echo "=== DISK BEFORE ==="
df -h "$WORK" || true
echo

# -------------------------
# ENV
# -------------------------

if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"
fi

source "$VENV/bin/activate"

python -m pip install -U pip wheel setuptools

# Torch: A100 + cu124-friendly вариант.
# Если torch уже стоит, не трогаем.
python - <<'PY'
try:
    import torch
    print("torch already installed:", torch.__version__, "cuda:", torch.version.cuda)
except Exception:
    raise SystemExit(7)
PY

if [ "$?" -eq 7 ]; then
  echo "Installing torch cu124..."
  python -m pip install --index-url https://download.pytorch.org/whl/cu124 \
    torch torchvision torchaudio
fi

python -m pip install -U \
  huggingface_hub hf_transfer \
  transformers accelerate safetensors timm einops \
  numpy pandas scipy scikit-image scikit-learn \
  pillow opencv-python tqdm matplotlib \
  albumentations segmentation-models-pytorch \
  monai ultralytics nnunetv2

# SAM2 repo может быть капризный, поэтому не валим весь скрипт, если он не поставился.
python -m pip install -U "git+https://github.com/facebookresearch/sam2.git" || true

export HF_HOME="$WORK/.hf"
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p "$HF_HOME"

# -------------------------
# HF downloader
# -------------------------

cat > "$WORK/_download_hf_models.py" <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
import os, sys, json, traceback

WORK = Path("/home/tahiti/uzi")
HF_LOCAL = WORK / "models" / "hf"
LOGS = WORK / "logs_download"
HF_LOCAL.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

MODE = sys.argv[1] if len(sys.argv) > 1 else "core"

def safe_name(repo_id: str) -> str:
    return repo_id.replace("/", "__").replace(":", "__")

CORE_MODELS = [
    # Main segmentation transformers
    {
        "repo": "nvidia/segformer-b0-finetuned-ade-512-512",
        "tag": "segformer_b0",
        "patterns": None,
    },
    {
        "repo": "nvidia/segformer-b1-finetuned-ade-512-512",
        "tag": "segformer_b1",
        "patterns": None,
    },

    # Visual-token / frozen-feature baselines
    {
        "repo": "facebook/dinov2-small",
        "tag": "dinov2_small",
        "patterns": None,
    },
    {
        "repo": "facebook/dinov2-base",
        "tag": "dinov2_base",
        "patterns": None,
    },

    # Mask-query segmentation baseline
    {
        "repo": "facebook/mask2former-swin-tiny-ade-semantic",
        "tag": "mask2former_tiny",
        "patterns": None,
    },

    # Text/VLM segmentation baseline
    {
        "repo": "CIDAS/clipseg-rd64-refined",
        "tag": "clipseg_rd64_refined",
        "patterns": None,
    },

    # Medical promptable baseline
    {
        "repo": "wanglab/medsam-vit-base",
        "tag": "medsam_vit_base",
        "patterns": None,
    },

    # SAM2.1 lightweight propagation baselines
    {
        "repo": "facebook/sam2.1-hiera-tiny",
        "tag": "sam2_1_tiny",
        "patterns": ["*.pt", "*.yaml", "*.json", "*.txt", "*.md"],
    },
    {
        "repo": "facebook/sam2.1-hiera-small",
        "tag": "sam2_1_small",
        "patterns": ["*.pt", "*.yaml", "*.json", "*.txt", "*.md"],
    },
]

FULL_EXTRA_MODELS = [
    # Heavier visual-token model
    {
        "repo": "facebook/dinov2-with-registers-base",
        "tag": "dinov2_registers_base",
        "patterns": None,
    },

    # Stronger Mask2Former
    {
        "repo": "facebook/mask2former-swin-small-ade-semantic",
        "tag": "mask2former_small",
        "patterns": None,
    },

    # Larger SAM2.1
    {
        "repo": "facebook/sam2.1-hiera-base-plus",
        "tag": "sam2_1_base_plus",
        "patterns": ["*.pt", "*.yaml", "*.json", "*.txt", "*.md"],
    },

    # Medical SAM2
    {
        "repo": "wanglab/MedSAM2",
        "tag": "medsam2",
        "patterns": None,
    },
]

models = CORE_MODELS
if MODE == "full":
    models = CORE_MODELS + FULL_EXTRA_MODELS

records = []

for m in models:
    repo = m["repo"]
    tag = m["tag"]
    patterns = m.get("patterns", None)

    local_dir = HF_LOCAL / tag
    print("\n" + "=" * 80)
    print("Downloading:", repo)
    print("Local dir:", local_dir)

    try:
        kwargs = dict(
            repo_id=repo,
            local_dir=str(local_dir),
            resume_download=True,
        )

        if patterns:
            kwargs["allow_patterns"] = patterns

        path = snapshot_download(**kwargs)

        records.append({
            "repo": repo,
            "tag": tag,
            "status": "ok",
            "path": str(path),
            "local_dir": str(local_dir),
        })

        print("OK:", path)

    except Exception as e:
        records.append({
            "repo": repo,
            "tag": tag,
            "status": "failed",
            "error": repr(e),
            "local_dir": str(local_dir),
        })

        print("FAILED:", repo)
        traceback.print_exc()

out = LOGS / f"hf_download_manifest_{MODE}.json"
out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nSaved manifest:", out)

failed = [r for r in records if r["status"] != "ok"]
if failed:
    print("\nFAILED MODELS:")
    for r in failed:
        print("-", r["repo"], r.get("error", ""))
else:
    print("\nAll HF downloads OK")
PY

python "$WORK/_download_hf_models.py" "$MODE" | tee "$LOGS/hf_download_${MODE}.log"

# -------------------------
# YOLO segmentation weights
# -------------------------

cd "$YOLO_DIR"

cat > "$WORK/_download_yolo_models.py" <<'PY'
from pathlib import Path
from ultralytics import YOLO
import traceback

out = Path("/home/tahiti/uzi/models/yolo")
out.mkdir(parents=True, exist_ok=True)

weights = [
    "yolo11n-seg.pt",
    "yolo11s-seg.pt",
    "yolov8n-seg.pt",
    "yolov8s-seg.pt",
]

for w in weights:
    print("\nDownloading/loading:", w)
    try:
        model = YOLO(w)
        print("OK:", w)
    except Exception:
        print("FAILED:", w)
        traceback.print_exc()
PY

python "$WORK/_download_yolo_models.py" | tee "$LOGS/yolo_download.log"

# -------------------------
# Optional repos for fancy methods
# -------------------------

cd "$REPOS"

if [ ! -d "$REPOS/UltraSam" ]; then
  git clone https://github.com/CAMMA-public/UltraSam.git "$REPOS/UltraSam" || true
fi

# pix2pix/CycleGAN baseline repo
if [ ! -d "$REPOS/pytorch-CycleGAN-and-pix2pix" ]; then
  git clone https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix.git "$REPOS/pytorch-CycleGAN-and-pix2pix" || true
fi

# nnU-Net is installed via pip; create folders for it
mkdir -p "$WORK/nnUNet_raw" "$WORK/nnUNet_preprocessed" "$WORK/nnUNet_results"

cat > "$WORK/env_uzi.sh" <<'ENV'
export UZI_WORK=/home/tahiti/uzi
export HF_HOME=/home/tahiti/uzi/.hf
export HF_HUB_ENABLE_HF_TRANSFER=1

export nnUNet_raw=/home/tahiti/uzi/nnUNet_raw
export nnUNet_preprocessed=/home/tahiti/uzi/nnUNet_preprocessed
export nnUNet_results=/home/tahiti/uzi/nnUNet_results

source /home/tahiti/uzi/.venv_uzi/bin/activate
ENV

# -------------------------
# Report
# -------------------------

echo
echo "=== DISK AFTER ==="
df -h "$WORK" || true
echo

echo "=== MODEL DIRS ==="
du -sh "$MODELS"/* 2>/dev/null || true
echo

echo "=== HF LOCAL ==="
find "$HF_LOCAL" -maxdepth 2 -type d | sort
echo

echo "DONE."
echo "Use:"
echo "  source /home/tahiti/uzi/env_uzi.sh"
