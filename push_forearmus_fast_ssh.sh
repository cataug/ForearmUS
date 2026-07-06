#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/home/tahiti/uzi"
REMOTE="git@github.com:cataug/ForearmUS.git"
BRANCH="main"
SAMPLE_N=100

cd "$ROOT"

export GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new"

echo "=== 1/7 SSH and repository check ==="
timeout 25 git ls-remote "$REMOTE" >/dev/null

echo "=== 2/7 Initialize Git ==="
[ -d .git ] || git init -b "$BRANCH"
git branch -M "$BRANCH"
git config user.name "$(git config user.name || echo 'Ivan Ivan')"
git config user.email "$(git config user.email || echo 'catauggie@gmail.com')"

git remote get-url origin >/dev/null 2>&1 \
  && git remote set-url origin "$REMOTE" \
  || git remote add origin "$REMOTE"

echo "=== 3/7 Write publish policy ==="
cat > .gitignore <<'EOF'
# Environments and caches
.venv*/
__pycache__/
*.py[cod]
.cache/
.ipynb_checkpoints/

# Full datasets and archives
*.zip
*.ZIP
/coco_data/images/**
/coco_data/*.zip
/models/
/hf_models/

# Raw training outputs and heavyweight artifacts
/runs_*/
/logs_runs/
/STATS/**/*.pt
/STATS/**/*.pth
/STATS/**/*.ckpt
*.pt
*.pth
*.ckpt
*.onnx
*.engine
*.tif
*.tiff

# System clutter
*.core
core.*
EOF

cat > DATASET_SUBSET_NOTICE.md <<EOF
# ForearmUS data policy

The repository contains a deterministic sample of ${SAMPLE_N} images from
\`coco_data/images\`, not the complete ultrasound dataset.

Full training data, archives, environments, model weights, and raw run folders
are intentionally excluded from GitHub.
EOF

echo "=== 4/7 Select ${SAMPLE_N} ultrasound images ==="
python3 - <<'PY'
from pathlib import Path
import csv
import re

root = Path("/home/tahiti/uzi")
image_root = root / "coco_data/images"
n = 100

def key(p):
    return [int(x) if x.isdigit() else x.lower()
            for x in re.split(r"(\d+)", str(p))]

images = sorted(
    [p for p in image_root.rglob("*") if p.is_file()],
    key=lambda p: key(p.relative_to(image_root)),
)

picked = []
if images:
    count = min(n, len(images))
    indices = sorted({round(i * (len(images)-1) / max(count-1, 1)) for i in range(count)})
    picked = [images[i] for i in indices]

with (root / "GIT_SAMPLE_IMAGES.txt").open("w", encoding="utf-8") as f:
    for p in picked:
        f.write(str(p.relative_to(root)) + "\n")

with (root / "COCO_IMAGE_SAMPLE_MANIFEST.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["sample_id", "relative_path", "size_bytes"])
    for i, p in enumerate(picked, 1):
        w.writerow([i, p.relative_to(root), p.stat().st_size])

print(f"Available images: {len(images)}")
print(f"Selected images:  {len(picked)}")
PY

echo "=== 5/7 Clear stale staging and add repository files ==="
git rm -r --cached --ignore-unmatch . >/dev/null 2>&1 || true

git add \
  '*.py' '*.sh' '*.md' '*.txt' '*.json' '*.yaml' '*.yml' '*.csv' \
  '*.pdf' '*.png' '*.jpg' '*.jpeg' \
  .gitignore DATASET_SUBSET_NOTICE.md \
  GIT_SAMPLE_IMAGES.txt COCO_IMAGE_SAMPLE_MANIFEST.csv \
  2>/dev/null || true

while IFS= read -r f; do
  [ -n "$f" ] && git add -f -- "$f"
done < GIT_SAMPLE_IMAGES.txt

echo "=== 6/7 Staged files ==="
git diff --cached --name-only | tee GIT_TRACKED_FILES.txt | wc -l
git status --short | sed -n '1,100p'

if git diff --cached --quiet; then
  echo "ERROR: nothing staged."
  exit 1
fi

echo "=== 7/7 Commit and push ==="
git commit -m "Initial ForearmUS code, statistics, results, and 100-image sample"

if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
  git fetch origin "$BRANCH"
  git merge --allow-unrelated-histories --no-edit "origin/$BRANCH" || true
fi

git push -u origin "$BRANCH"

echo
echo "DONE: https://github.com/cataug/ForearmUS"
