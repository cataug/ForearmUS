#!/usr/bin/env bash
set -euo pipefail

WORK="/home/tahiti/uzi"
MODELS="$WORK/models"
HF="$MODELS/hf"
YOLO="$MODELS/yolo"
LINKS="$MODELS/linked_existing"
REPORTS="$MODELS/_check_reports"

mkdir -p "$HF" "$YOLO" "$LINKS" "$REPORTS"

echo "=== UZI model quick check + symlink repair ==="
echo "WORK=$WORK"
echo "HF=$HF"
echo "YOLO=$YOLO"
echo "LINKS=$LINKS"
echo "NO pip, NO venv changes."
echo

python3 - <<'PY'
from pathlib import Path
import os
import csv
import json
import time
import re
from datetime import datetime

WORK = Path("/home/tahiti/uzi")
MODELS = WORK / "models"
HF = MODELS / "hf"
YOLO = MODELS / "yolo"
LINKS = MODELS / "linked_existing"
REPORTS = MODELS / "_check_reports"

for p in [HF, YOLO, LINKS, REPORTS]:
    p.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Expected models for our UZI plan
# ------------------------------------------------------------

EXPECTED_HF = {
    # main segmentation
    "segformer_b0": {
        "repo": "nvidia/segformer-b0-finetuned-ade-512-512",
        "need_any": ["config.json"],
        "need_weight_ext": [".bin", ".safetensors"],
        "search": [
            "segformer-b0",
            "models--nvidia--segformer-b0-finetuned-ade-512-512",
            "segformer_b0",
        ],
    },
    "segformer_b1": {
        "repo": "nvidia/segformer-b1-finetuned-ade-512-512",
        "need_any": ["config.json"],
        "need_weight_ext": [".bin", ".safetensors"],
        "search": [
            "segformer-b1",
            "models--nvidia--segformer-b1-finetuned-ade-512-512",
            "segformer_b1",
        ],
    },

    # visual tokens
    "dinov2_small": {
        "repo": "facebook/dinov2-small",
        "need_any": ["config.json"],
        "need_weight_ext": [".bin", ".safetensors"],
        "search": [
            "dinov2-small",
            "models--facebook--dinov2-small",
            "dinov2_small",
        ],
    },
    "dinov2_base": {
        "repo": "facebook/dinov2-base",
        "need_any": ["config.json"],
        "need_weight_ext": [".bin", ".safetensors"],
        "search": [
            "dinov2-base",
            "models--facebook--dinov2-base",
            "dinov2_base",
        ],
    },

    # mask-query segmentation
    "mask2former_tiny": {
        "repo": "facebook/mask2former-swin-tiny-ade-semantic",
        "need_any": ["config.json"],
        "need_weight_ext": [".bin", ".safetensors"],
        "search": [
            "mask2former-swin-tiny",
            "models--facebook--mask2former-swin-tiny-ade-semantic",
            "mask2former_tiny",
        ],
    },

    # VLM/text prompt segmentation
    "clipseg_rd64_refined": {
        "repo": "CIDAS/clipseg-rd64-refined",
        "need_any": ["config.json"],
        "need_weight_ext": [".bin", ".safetensors"],
        "search": [
            "clipseg-rd64-refined",
            "models--CIDAS--clipseg-rd64-refined",
            "clipseg_rd64_refined",
        ],
    },

    # medical promptable segmentation
    "medsam_vit_base": {
        "repo": "wanglab/medsam-vit-base",
        "need_any": [],
        "need_weight_ext": [".pth", ".pt", ".bin", ".safetensors"],
        "search": [
            "medsam-vit-base",
            "models--wanglab--medsam-vit-base",
            "medsam_vit_base",
            "medsam",
        ],
    },

    # SAM2 propagation
    "sam2_1_tiny": {
        "repo": "facebook/sam2.1-hiera-tiny",
        "need_any": [],
        "need_weight_ext": [".pt", ".pth", ".safetensors"],
        "search": [
            "sam2.1-hiera-tiny",
            "models--facebook--sam2.1-hiera-tiny",
            "sam2_1_tiny",
        ],
    },
    "sam2_1_small": {
        "repo": "facebook/sam2.1-hiera-small",
        "need_any": [],
        "need_weight_ext": [".pt", ".pth", ".safetensors"],
        "search": [
            "sam2.1-hiera-small",
            "models--facebook--sam2.1-hiera-small",
            "sam2_1_small",
        ],
    },
}

# Existing models useful for plan; if found elsewhere, link into /home/tahiti/uzi/models/linked_existing
EXISTING_USEFUL = {
    "clip_vit_base": [
        "/home/tahiti/MARINE_DATASETS/MARINE_MODELS/clip_vit_base",
        "/home/tahiti/Forensics/models/clip_vit_base_patch32",
        "/home/tahiti/UME2026/models/hf_cache/models--openai--clip-vit-base-patch32",
    ],
    "clip_vit_large": [
        "/home/tahiti/MARINE_DATASETS/MARINE_MODELS/clip_vit_large",
    ],
    "openclip_laion_b32": [
        "/home/tahiti/UME2026/models/hf_cache/openclip/models--laion--CLIP-ViT-B-32-laion2B-s34B-b79K",
        "/home/tahiti/.cache/huggingface/hub/models--laion--CLIP-ViT-B-32-laion2B-s34B-b79K",
    ],
    "siglip_base_patch16_224": [
        "/home/tahiti/IconoBench/models/siglip_base_patch16_224",
        "/home/tahiti/HyperTree/models/hf/siglip-base-patch16-224",
    ],
    "grounding_dino_base": [
        "/home/tahiti/MARINE_DATASETS/MARINE_MODELS/grounding_dino_base",
    ],
    "grounding_dino_tiny": [
        "/home/tahiti/MARINE_DATASETS/MARINE_MODELS/grounding_dino_tiny",
    ],
    "owlvit_base": [
        "/home/tahiti/MARINE_DATASETS/MARINE_MODELS/owlvit_base",
    ],
    "owlvit_large": [
        "/home/tahiti/MARINE_DATASETS/MARINE_MODELS/owlvit_large",
    ],
    "blip_vqa_base": [
        "/home/tahiti/ACVR/hf_cache/transformers/models--Salesforce--blip-vqa-base",
    ],
    "stable_diffusion_v1_5": [
        "/home/tahiti/UME2026/models/sd15",
        "/home/tahiti/UME2026/models/hf_cache/models--stable-diffusion-v1-5--stable-diffusion-v1-5",
    ],
    "qwen2_5_vl_3b": [
        "/home/tahiti/ARTeccv/models/qwen2_5_vl_3b_instruct",
    ],
    "llava_onevision_0_5b": [
        "/home/tahiti/ARTeccv/models/llava_onevision_qwen2_0_5b_ov_hf",
    ],
}

YOLO_EXPECTED = [
    "yolo11n-seg.pt",
    "yolo11s-seg.pt",
    "yolov8n-seg.pt",
    "yolov8s-seg.pt",
]

SEARCH_ROOTS = [
    Path("/home/tahiti/uzi"),
    Path("/home/tahiti/.cache/huggingface"),
    Path("/home/tahiti/.cache/ultralytics"),
    Path("/home/tahiti/MARINE_DATASETS/MARINE_MODELS"),
    Path("/home/tahiti/UME2026/models"),
    Path("/home/tahiti/ARTeccv/models"),
    Path("/home/tahiti/ACVR/hf_cache"),
    Path("/home/tahiti/IconoBench/models"),
    Path("/home/tahiti/HyperTree/models"),
    Path("/home/tahiti/Forensics/models"),
    Path("/home/tahiti/Malashin_Projects/hf_models"),
    Path("/home/tahiti/Malashin_Projects/hf_cache_llm"),
]

WEIGHT_EXTS = {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx"}


def human_size(n):
    n = float(n)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PB"


def dir_size_fast(p, max_files=3000):
    total = 0
    count = 0
    try:
        for root, dirs, files in os.walk(p):
            dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", ".ipynb_checkpoints"}]
            for f in files:
                fp = Path(root) / f
                try:
                    total += fp.stat().st_size
                    count += 1
                except Exception:
                    pass
                if count >= max_files:
                    return total, count, True
    except Exception:
        pass
    return total, count, False


def has_weight_file(p, exts):
    if not p.exists():
        return False
    try:
        for fp in p.rglob("*"):
            if fp.is_file() and fp.suffix.lower() in set(exts):
                return True
    except Exception:
        pass
    return False


def has_named_file(p, names):
    if not names:
        return True
    try:
        existing = {x.name for x in p.rglob("*") if x.is_file()}
        return any(n in existing for n in names)
    except Exception:
        return False


def model_status(path, spec):
    p = Path(path)
    if not p.exists():
        return "missing", "path_missing"

    weight_ok = has_weight_file(p, spec.get("need_weight_ext", WEIGHT_EXTS))
    named_ok = has_named_file(p, spec.get("need_any", []))

    if weight_ok and named_ok:
        return "ok", "weights_and_required_files_found"
    if weight_ok:
        return "partial", "weights_found_but_required_files_missing"
    if named_ok:
        return "partial", "required_files_found_but_no_weights"
    return "bad", "no_obvious_model_weights"


def safe_symlink(src, dst):
    src = Path(src).resolve()
    dst = Path(dst)

    if not src.exists():
        return "source_missing"

    if dst.exists() or dst.is_symlink():
        try:
            if dst.resolve() == src:
                return "already_linked"
        except Exception:
            pass
        return "target_exists"

    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(str(src), str(dst))
    return "linked"


def find_candidates_by_patterns(patterns, max_hits=20):
    hits = []
    lowered = [p.lower() for p in patterns]

    for root in SEARCH_ROOTS:
        if not root.exists():
            continue

        # shallow-ish search; enough for HF cache and known model dirs
        try:
            for dirpath, dirnames, filenames in os.walk(root):
                dpath = Path(dirpath)
                s = str(dpath).lower()

                # avoid huge noisy folders
                dirnames[:] = [
                    d for d in dirnames
                    if d not in {".git", "__pycache__", ".ipynb_checkpoints", "datasets", "images", "frames"}
                ]

                if any(pat in s for pat in lowered):
                    if has_weight_file(dpath, WEIGHT_EXTS):
                        hits.append(dpath)
                        if len(hits) >= max_hits:
                            return hits

                # Also inspect filenames
                fs = " ".join(filenames).lower()
                if any(pat in fs for pat in lowered):
                    if has_weight_file(dpath, WEIGHT_EXTS):
                        hits.append(dpath)
                        if len(hits) >= max_hits:
                            return hits
        except Exception:
            continue

    # unique
    uniq = []
    seen = set()
    for h in hits:
        r = str(h.resolve())
        if r not in seen:
            uniq.append(h)
            seen.add(r)
    return uniq


def pick_best_candidate(cands, spec):
    scored = []
    for c in cands:
        status, reason = model_status(c, spec)
        size, nfiles, trunc = dir_size_fast(c, max_files=1500)
        score = 0
        if status == "ok":
            score += 100
        elif status == "partial":
            score += 50
        score += min(size / (1024**3), 10)
        scored.append((score, c, status, reason, size, nfiles))
    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[0] if scored else None


# ------------------------------------------------------------
# Check expected HF local dirs and symlink missing if found
# ------------------------------------------------------------

rows = []

for alias, spec in EXPECTED_HF.items():
    local = HF / alias
    status, reason = model_status(local, spec)

    link_action = ""
    linked_from = ""

    if status not in {"ok", "partial"}:
        cands = find_candidates_by_patterns(spec["search"], max_hits=30)
        best = pick_best_candidate(cands, spec)

        if best is not None:
            score, src, src_status, src_reason, size, nfiles = best
            action = safe_symlink(src, local)
            link_action = action
            linked_from = str(src)
            if action in {"linked", "already_linked", "target_exists"}:
                status, reason = model_status(local, spec)
        else:
            link_action = "no_candidate_found"

    size, nfiles, trunc = dir_size_fast(local, max_files=1500) if local.exists() else (0, 0, False)

    rows.append({
        "group": "expected_hf",
        "alias": alias,
        "repo": spec["repo"],
        "local_path": str(local),
        "status": status,
        "reason": reason,
        "size": human_size(size),
        "size_bytes": size,
        "nfiles_scanned": nfiles,
        "scan_truncated": trunc,
        "link_action": link_action,
        "linked_from": linked_from,
    })


# ------------------------------------------------------------
# Link useful already-existing models
# ------------------------------------------------------------

for alias, paths in EXISTING_USEFUL.items():
    dst = LINKS / alias

    existing_src = None
    for p in paths:
        pp = Path(p)
        if pp.exists():
            existing_src = pp
            break

    action = ""
    status = "missing"
    reason = "no_candidate_path_exists"
    size = 0
    nfiles = 0
    trunc = False

    if existing_src is not None:
        action = safe_symlink(existing_src, dst)
        status = "ok" if dst.exists() or dst.is_symlink() else "partial"
        reason = action
        size, nfiles, trunc = dir_size_fast(existing_src, max_files=1500)

    rows.append({
        "group": "linked_existing",
        "alias": alias,
        "repo": "",
        "local_path": str(dst),
        "status": status,
        "reason": reason,
        "size": human_size(size),
        "size_bytes": size,
        "nfiles_scanned": nfiles,
        "scan_truncated": trunc,
        "link_action": action,
        "linked_from": str(existing_src) if existing_src else "",
    })


# ------------------------------------------------------------
# YOLO check and link if found elsewhere
# ------------------------------------------------------------

for fname in YOLO_EXPECTED:
    local = YOLO / fname
    status = "ok" if local.exists() and local.stat().st_size > 1024 * 1024 else "missing"
    reason = "file_exists" if status == "ok" else "missing_or_too_small"
    link_action = ""
    linked_from = ""
    size = local.stat().st_size if local.exists() else 0

    if status != "ok":
        hits = []
        for root in [
            Path("/home/tahiti"),
            Path("/home/tahiti/.cache/ultralytics"),
            Path("/home/tahiti/uzi"),
        ]:
            if not root.exists():
                continue
            try:
                for fp in root.rglob(fname):
                    if fp.is_file() and fp.stat().st_size > 1024 * 1024:
                        hits.append(fp)
                        break
            except Exception:
                pass
            if hits:
                break

        if hits:
            action = safe_symlink(hits[0], local)
            link_action = action
            linked_from = str(hits[0])
            if local.exists():
                status = "ok"
                reason = "linked_existing_yolo_weight"
                size = local.stat().st_size
        else:
            link_action = "no_candidate_found"

    rows.append({
        "group": "yolo",
        "alias": fname,
        "repo": "",
        "local_path": str(local),
        "status": status,
        "reason": reason,
        "size": human_size(size),
        "size_bytes": size,
        "nfiles_scanned": 1 if size else 0,
        "scan_truncated": False,
        "link_action": link_action,
        "linked_from": linked_from,
    })


# ------------------------------------------------------------
# Save reports
# ------------------------------------------------------------

csv_path = REPORTS / "uzi_model_check_and_links.csv"
md_path = REPORTS / "uzi_model_check_and_links.md"
json_path = REPORTS / "uzi_model_check_and_links.json"

fields = [
    "group", "alias", "status", "reason", "size", "local_path",
    "link_action", "linked_from", "repo", "size_bytes", "nfiles_scanned", "scan_truncated",
]

with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

with open(md_path, "w", encoding="utf-8") as f:
    f.write("# UZI model quick check and symlink report\n\n")
    f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    f.write(f"- HF dir: `{HF}`\n")
    f.write(f"- YOLO dir: `{YOLO}`\n")
    f.write(f"- linked existing dir: `{LINKS}`\n\n")

    for group in ["expected_hf", "yolo", "linked_existing"]:
        f.write(f"## {group}\n\n")
        f.write("| status | alias | size | path | link |\n")
        f.write("|---|---|---:|---|---|\n")
        for r in rows:
            if r["group"] != group:
                continue
            link = r["linked_from"] if r["linked_from"] else r["link_action"]
            f.write(f"| {r['status']} | `{r['alias']}` | {r['size']} | `{r['local_path']}` | `{link}` |\n")
        f.write("\n")

ok = sum(1 for r in rows if r["status"] == "ok")
partial = sum(1 for r in rows if r["status"] == "partial")
missing = sum(1 for r in rows if r["status"] in {"missing", "bad"})

print("\n=== SUMMARY ===")
print("OK:", ok)
print("PARTIAL:", partial)
print("MISSING/BAD:", missing)
print()
print("Reports:")
print(csv_path)
print(md_path)
print(json_path)
print()

print("=== EXPECTED HF ===")
for r in rows:
    if r["group"] == "expected_hf":
        print(f"{r['status']:8s} | {r['alias']:24s} | {r['size']:>10s} | {r['local_path']}")
        if r["linked_from"]:
            print(f"          linked_from: {r['linked_from']}")

print("\n=== YOLO ===")
for r in rows:
    if r["group"] == "yolo":
        print(f"{r['status']:8s} | {r['alias']:24s} | {r['size']:>10s} | {r['local_path']}")

print("\n=== LINKED EXISTING ===")
for r in rows:
    if r["group"] == "linked_existing":
        print(f"{r['status']:8s} | {r['alias']:24s} | {r['size']:>10s} | {r['local_path']}")
        if r["linked_from"]:
            print(f"          -> {r['linked_from']}")
PY

echo
echo "=== Report ==="
cat "$REPORTS/uzi_model_check_and_links.md"

echo
echo "=== Tree ==="
find "$MODELS" -maxdepth 3 \( -type l -o -type d -o -type f \) | sort | head -300
