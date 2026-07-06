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
