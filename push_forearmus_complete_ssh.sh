#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/home/tahiti/uzi"
REMOTE="git@github.com:cataug/ForearmUS.git"
BRANCH="main"
SAMPLE_N=100
MAX_FILE_MB=95

cd "$ROOT"
export ROOT REMOTE BRANCH SAMPLE_N MAX_FILE_MB
export GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new"

echo "============================================================"
echo "FOREARMUS: COMPLETE CODE + RESULTS + STATS PUSH"
echo "root:      $ROOT"
echo "remote:    $REMOTE"
echo "branch:    $BRANCH"
echo "images:    $SAMPLE_N original images only"
echo "max file:  ${MAX_FILE_MB} MB without Git LFS"
echo "time:      $(date '+%F %T')"
echo "============================================================"

echo "[1/8] Checking GitHub SSH access..."
timeout 30 git ls-remote "$REMOTE" >/dev/null

echo "[2/8] Preparing local Git repository..."
if [ ! -d ".git" ]; then
    git init -b "$BRANCH"
else
    git branch -M "$BRANCH"
fi

git config user.name "$(git config user.name || echo 'Ivan Ivan')"
git config user.email "$(git config user.email || echo 'catauggie@gmail.com')"

if git remote get-url origin >/dev/null 2>&1; then
    git remote set-url origin "$REMOTE"
else
    git remote add origin "$REMOTE"
fi

echo "[3/8] Building complete publish manifest..."

python3 - <<'PY'
from __future__ import annotations

import csv
import hashlib
import os
import re
from pathlib import Path

root = Path(os.environ["ROOT"]).resolve()
sample_n = int(os.environ["SAMPLE_N"])
max_bytes = int(os.environ["MAX_FILE_MB"]) * 1024 * 1024

image_root = root / "coco_data" / "images"

sample_list = root / "GIT_SAMPLE_IMAGES.txt"
sample_manifest = root / "COCO_IMAGE_SAMPLE_MANIFEST.csv"
excluded_manifest = root / "GIT_EXCLUDED_FILES.tsv"
included_manifest = root / "GIT_PUBLISH_MANIFEST.tsv"
nul_manifest = root / "GIT_PUBLISH_MANIFEST.nul"
dataset_notice = root / "DATASET_SUBSET_NOTICE.md"
gitignore = root / ".gitignore"

WEIGHT_EXTENSIONS = {
    ".pt", ".pth", ".ckpt", ".onnx", ".engine", ".safetensors",
    ".tflite", ".mlmodel", ".h5", ".keras",
}

ARCHIVE_EXTENSIONS = {
    ".zip", ".7z", ".rar", ".tar", ".gz", ".bz2", ".xz",
}

SKIP_DIR_NAMES = {
    ".git",
    ".venv",
    ".venv_a100",
    "__pycache__",
    ".cache",
    "models",
    "hf_models",
    "wandb",
    "tensorboard",
    "checkpoints",
}


def natural_key(value):
    return [
        int(x) if x.isdigit() else x.lower()
        for x in re.split(r"(\d+)", str(value))
    ]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------
# Deterministic 100-image subset from raw image corpus.
# ------------------------------------------------------------

images = []
if image_root.exists():
    images = sorted(
        [p for p in image_root.rglob("*") if p.is_file()],
        key=lambda p: natural_key(p.relative_to(image_root)),
    )

selected = []
if images:
    n = min(sample_n, len(images))
    if n == 1:
        selected = [images[0]]
    else:
        indices = sorted({
            round(i * (len(images) - 1) / (n - 1))
            for i in range(n)
        })
        selected = [images[i] for i in indices]

selected_rel = {
    p.relative_to(root).as_posix()
    for p in selected
}

sample_list.write_text(
    "\n".join(sorted(selected_rel)) + ("\n" if selected_rel else ""),
    encoding="utf-8",
)

with sample_manifest.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["sample_id", "relative_path", "size_bytes", "sha256"])

    for idx, path in enumerate(selected, start=1):
        writer.writerow([
            idx,
            path.relative_to(root).as_posix(),
            path.stat().st_size,
            sha256(path),
        ])


# ------------------------------------------------------------
# Replace prior overly restrictive publishing rules.
# ------------------------------------------------------------

begin = "# BEGIN ForearmUS publish filter"
end = "# END ForearmUS publish filter"

old_ignore = gitignore.read_text(encoding="utf-8") if gitignore.exists() else ""

old_ignore = re.sub(
    re.escape(begin) + r".*?" + re.escape(end) + r"\n?",
    "",
    old_ignore,
    flags=re.DOTALL,
)

# Remove the earlier exclusions that accidentally hid results/statistics.
remove_exact = {
    "/runs_*/",
    "/logs_runs/",
}

kept_lines = [
    line for line in old_ignore.splitlines()
    if line.strip() not in remove_exact
]

ignore_block = f"""
{begin}
# Local environments and caches
.venv*/
__pycache__/
*.py[cod]
.cache/
.ipynb_checkpoints/

# Large raw assets and compressed archives
*.zip
*.ZIP
*.7z
*.rar
*.tar
*.gz
*.bz2
*.xz
/models/
/hf_models/
/coco_data/images/**

# Model weights and checkpoint binaries
*.pt
*.pth
*.ckpt
*.onnx
*.engine
*.safetensors
*.tflite
*.mlmodel
*.h5
*.keras

# System crash files
core
core.*
*.core
{end}
""".strip()

gitignore.write_text(
    "\n".join(kept_lines).rstrip() + "\n\n" + ignore_block + "\n",
    encoding="utf-8",
)

dataset_notice.write_text(
    "# ForearmUS repository data policy\n\n"
    f"The repository includes all code, experiment metadata, metrics, logs, "
    f"statistics, generated figures, qualitative outputs, and a deterministic "
    f"sample of **{len(selected)}** original images from `coco_data/images`.\n\n"
    "The complete raw ultrasound image corpus, downloaded archives, virtual "
    "environments, and model checkpoint binaries are intentionally excluded.\n\n"
    "The exact image subset is documented in `COCO_IMAGE_SAMPLE_MANIFEST.csv`.\n"
    "Every skipped oversized file is documented in `GIT_EXCLUDED_FILES.tsv`.\n",
    encoding="utf-8",
)


# ------------------------------------------------------------
# Include all meaningful project artifacts.
# ------------------------------------------------------------

included = []
excluded = []

for current_dir, dirnames, filenames in os.walk(root):
    current = Path(current_dir)
    rel_dir = current.relative_to(root)

    # Never enter raw full image directory: selected images are injected separately.
    if rel_dir.as_posix() == "coco_data/images":
        dirnames[:] = []
        continue

    # Prune environments, model caches, checkpoints, Git internals.
    dirnames[:] = [
        d for d in dirnames
        if d not in SKIP_DIR_NAMES
    ]

    for filename in filenames:
        path = current / filename
        rel = path.relative_to(root).as_posix()

        # Raw image corpus is handled separately.
        if rel.startswith("coco_data/images/"):
            continue

        suffix = path.suffix.lower()

        try:
            size = path.stat().st_size
        except OSError:
            excluded.append((rel, "stat_error", ""))
            continue

        if suffix in ARCHIVE_EXTENSIONS:
            excluded.append((rel, "archive", size))
            continue

        if suffix in WEIGHT_EXTENSIONS:
            excluded.append((rel, "model_weight_or_checkpoint", size))
            continue

        if size > max_bytes:
            excluded.append((rel, f"over_{max_bytes // 1024 // 1024}_MB", size))
            continue

        included.append((rel, size))

# Add exactly the 100 selected source images.
for rel in sorted(selected_rel):
    path = root / rel
    if path.exists():
        included.append((rel, path.stat().st_size))

# Deduplicate and sort.
dedup = {}
for rel, size in included:
    dedup[rel] = size

included = sorted(dedup.items(), key=lambda x: natural_key(x[0]))
excluded = sorted(excluded, key=lambda x: (x[1], natural_key(x[0])))

with included_manifest.open("w", encoding="utf-8") as f:
    f.write("relative_path\tsize_bytes\tsize_mb\n")
    for rel, size in included:
        f.write(f"{rel}\t{size}\t{size / 1024 / 1024:.3f}\n")

with excluded_manifest.open("w", encoding="utf-8") as f:
    f.write("relative_path\treason\tsize_bytes\tsize_mb\n")
    for rel, reason, size in excluded:
        try:
            mb = float(size) / 1024 / 1024
            f.write(f"{rel}\t{reason}\t{size}\t{mb:.3f}\n")
        except Exception:
            f.write(f"{rel}\t{reason}\t{size}\t\n")

# Add generated documentation/manifests themselves.
mandatory = [
    ".gitignore",
    "DATASET_SUBSET_NOTICE.md",
    "GIT_SAMPLE_IMAGES.txt",
    "COCO_IMAGE_SAMPLE_MANIFEST.csv",
    "GIT_EXCLUDED_FILES.tsv",
    "GIT_PUBLISH_MANIFEST.tsv",
]

for rel in mandatory:
    path = root / rel
    if path.exists():
        dedup[rel] = path.stat().st_size

paths = sorted(dedup.keys(), key=natural_key)

with nul_manifest.open("wb") as f:
    for rel in paths:
        f.write(rel.encode("utf-8"))
        f.write(b"\0")

total_bytes = sum(dedup[p] for p in paths)

print(f"Raw images available:       {len(images)}")
print(f"Raw images selected:        {len(selected)}")
print(f"Files selected for Git:     {len(paths)}")
print(f"Selected publish size:      {total_bytes / 1024 / 1024 / 1024:.3f} GB")
print(f"Excluded files:             {len(excluded)}")
print()
print("Included categories:")
for prefix in ["STATS/", "runs_", "logs_runs/", "coco_data/", ""]:
    count = sum(1 for p in paths if p.startswith(prefix)) if prefix else 0
    if prefix:
        print(f"  {prefix:<14} {count}")

print()
print("IMPORTANT: STATS, runs_*, logs_runs, PDFs, PNGs, CSVs, JSONs, "
      "qualitative previews, and reports are included.")
PY

echo "[4/8] Manifest summary:"
tail -n +1 GIT_PUBLISH_MANIFEST.tsv | head -12
echo
echo "Selected files: $(($(wc -l < GIT_PUBLISH_MANIFEST.tsv) - 1))"
echo "Selected images: $(wc -l < GIT_SAMPLE_IMAGES.txt)"
echo
echo "Largest excluded files:"
head -12 GIT_EXCLUDED_FILES.tsv || true

echo "[5/8] Clearing old staging area..."
git reset

echo "[6/8] Staging complete code, results, statistics, logs, and visuals..."

python3 - <<'PY'
from pathlib import Path
import os
import subprocess
import sys

root = Path(os.environ["ROOT"])
manifest = root / "GIT_PUBLISH_MANIFEST.nul"

paths = [
    p.decode("utf-8")
    for p in manifest.read_bytes().split(b"\0")
    if p
]

batch_size = 250
total = len(paths)

for start in range(0, total, batch_size):
    batch = paths[start:start + batch_size]

    subprocess.run(
        ["git", "add", "-f", "--", *batch],
        cwd=root,
        check=True,
    )

    done = min(start + batch_size, total)
    print(f"  staged {done}/{total} files", flush=True)

print("Staging finished.", flush=True)
PY

echo "[7/8] Verifying staged repository contents..."
echo "Total staged files: $(git diff --cached --name-only | wc -l)"
echo "Tracked source-image subset: $(git diff --cached --name-only -- 'coco_data/images/**' | wc -l)"
echo "Tracked STATS files:         $(git diff --cached --name-only -- 'STATS/**' | wc -l)"
echo "Tracked run artifacts:       $(git diff --cached --name-only -- 'runs_*/**' | wc -l)"
echo "Tracked logs:                $(git diff --cached --name-only -- 'logs_runs/**' | wc -l)"
echo

git status --short | sed -n '1,120p'

if git diff --cached --quiet; then
    echo "ERROR: nothing staged."
    exit 1
fi

echo "[8/8] Commit and push..."

git commit -m "Add complete ForearmUS experiments, statistics, logs, and visuals"

if ! git push -u origin "$BRANCH"; then
    echo
    echo "Push was rejected because remote main has unrelated commits."
    echo "Fetching and merging remote history..."

    git fetch origin "$BRANCH"

    if ! git merge --allow-unrelated-histories --no-edit "origin/$BRANCH"; then
        echo
        echo "ERROR: merge conflict. Resolve it, then run:"
        echo "  cd $ROOT"
        echo "  git add -A"
        echo "  git commit"
        echo "  git push -u origin $BRANCH"
        exit 1
    fi

    git push -u origin "$BRANCH"
fi

echo
echo "============================================================"
echo "DONE"
echo "Repository: https://github.com/cataug/ForearmUS"
echo "Included: code + STATS + runs_* + logs_runs + visuals + tables"
echo "Raw images: deterministic 100-image subset"
echo "Skipped files: GIT_EXCLUDED_FILES.tsv"
echo "============================================================"
