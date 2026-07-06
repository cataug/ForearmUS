#!/usr/bin/env bash
set -euo pipefail

WORK="/home/tahiti/uzi"
DL_VENV="$WORK/.venv_download_only"
MODELS="$WORK/models"
HF_LOCAL="$MODELS/hf"
LOGS="$WORK/logs_download"

mkdir -p "$WORK" "$MODELS" "$HF_LOCAL" "$LOGS"

echo "=== SAFE UZI MODEL DOWNLOAD ==="
echo "WORK=$WORK"
echo "HF_LOCAL=$HF_LOCAL"
echo "This script DOES NOT touch .venv_a100"
echo

python3 -m venv "$DL_VENV"
source "$DL_VENV/bin/activate"

python -m pip install --upgrade pip
python -m pip install "huggingface_hub>=0.25,<1.0" hf_transfer

export HF_HOME="$WORK/.hf"
export HF_HUB_ENABLE_HF_TRANSFER=1

cat > "$WORK/_download_hf_uzi_safe.py" <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
import json
import traceback

WORK = Path("/home/tahiti/uzi")
HF_LOCAL = WORK / "models" / "hf"
LOGS = WORK / "logs_download"

HF_LOCAL.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

MODELS = [
    # core segmentation
    ("nvidia/segformer-b0-finetuned-ade-512-512", "segformer_b0"),
    ("nvidia/segformer-b1-finetuned-ade-512-512", "segformer_b1"),

    # visual-token baselines
    ("facebook/dinov2-small", "dinov2_small"),
    ("facebook/dinov2-base", "dinov2_base"),

    # mask-query segmentation
    ("facebook/mask2former-swin-tiny-ade-semantic", "mask2former_tiny"),

    # VLM/text-prompt segmentation
    ("CIDAS/clipseg-rd64-refined", "clipseg_rd64_refined"),

    # medical promptable segmentation
    ("wanglab/medsam-vit-base", "medsam_vit_base"),

    # SAM2.1 propagation candidates
    ("facebook/sam2.1-hiera-tiny", "sam2_1_tiny"),
    ("facebook/sam2.1-hiera-small", "sam2_1_small"),
]

records = []

for repo_id, tag in MODELS:
    local_dir = HF_LOCAL / tag

    print("\n" + "=" * 80)
    print("repo:", repo_id)
    print("to:", local_dir)

    try:
        path = snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            resume_download=True,
        )

        records.append({
            "repo_id": repo_id,
            "tag": tag,
            "status": "ok",
            "path": str(path),
        })

        print("OK:", path)

    except Exception as e:
        records.append({
            "repo_id": repo_id,
            "tag": tag,
            "status": "failed",
            "error": repr(e),
        })

        print("FAILED:", repo_id)
        traceback.print_exc()

out = LOGS / "uzi_hf_download_manifest_safe.json"
out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

print("\nSaved:", out)
print("\nSummary:")
for r in records:
    print(r["status"], r["tag"], r["repo_id"])
PY

python "$WORK/_download_hf_uzi_safe.py" | tee "$LOGS/uzi_hf_download_safe.log"

cat > "$WORK/env_uzi.sh" <<'ENV'
export UZI_WORK=/home/tahiti/uzi
export HF_HOME=/home/tahiti/uzi/.hf
export HF_HUB_ENABLE_HF_TRANSFER=1

export nnUNet_raw=/home/tahiti/uzi/nnUNet_raw
export nnUNet_preprocessed=/home/tahiti/uzi/nnUNet_preprocessed
export nnUNet_results=/home/tahiti/uzi/nnUNet_results

export VENV_A100=/home/tahiti/Malashin_Projects/.venv_a100

if [ -d "$VENV_A100" ]; then
  source "$VENV_A100/bin/activate"
fi
ENV

mkdir -p "$WORK/nnUNet_raw" "$WORK/nnUNet_preprocessed" "$WORK/nnUNet_results"

echo
echo "=== DONE ==="
echo "Models:"
du -sh "$HF_LOCAL"/* 2>/dev/null || true
echo
echo "Activation file:"
echo "$WORK/env_uzi.sh"
