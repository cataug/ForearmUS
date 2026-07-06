#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/home/tahiti/uzi"
REMOTE="git@github.com:cataug/ForearmUS.git"
BRANCH="main"
IMAGE_SAMPLE_N=100
MAX_FILE_MB=90

cd "$ROOT"

export GIT_SSH_COMMAND="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new"

echo "============================================================"
echo "FOREARMUS: SSH PUSH WITH DATA SUBSET"
echo "root:      $ROOT"
echo "remote:    $REMOTE"
echo "branch:    $BRANCH"
echo "images:    $IMAGE_SAMPLE_N from coco_data/images"
echo "max file:  ${MAX_FILE_MB} MB without Git LFS"
echo "time:      $(date '+%F %T')"
echo "============================================================"

# Verify SSH / repository access before doing anything.
if ! git ls-remote "$REMOTE" >/dev/null 2>&1; then
  echo "ERROR: cannot access $REMOTE via SSH."
  echo "Check: ssh -T git@github.com"
  exit 1
fi

# Keep or initialize the local Git repository.
if [ ! -d ".git" ]; then
  git init -b "$BRANCH"
else
  git branch -M "$BRANCH"
fi

if [ -z "$(git config user.name || true)" ]; then
  git config user.name "Ivan Ivan"
fi

if [ -z "$(git config user.email || true)" ]; then
  git config user.email "catauggie@gmail.com"
fi

if git remote get-url origin >/dev/null 2>&1; then
  git remote set-url origin "$REMOTE"
else
  git remote add origin "$REMOTE"
fi

# Create exact image subset and publishing exclusions.
export ROOT IMAGE_SAMPLE_N MAX_FILE_MB

python3 - <<'PY'
from pathlib import Path
import os
import csv
import hashlib
import re

root = Path(os.environ["ROOT"]).resolve()
n_requested = int(os.environ["IMAGE_SAMPLE_N"])
max_bytes = int(os.environ["MAX_FILE_MB"]) * 1024 * 1024

image_root = root / "coco_data" / "images"
sample_list = root / "GIT_SAMPLE_IMAGES.txt"
sample_manifest = root / "COCO_IMAGE_SAMPLE_MANIFEST.csv"
large_manifest = root / "GIT_EXCLUDED_LARGE_FILES.tsv"
notice = root / "DATASET_SUBSET_NOTICE.md"
gitignore = root / ".gitignore"

def natural_key(value):
    return [
        int(x) if x.isdigit() else x.lower()
        for x in re.split(r"(\d+)", str(value))
    ]

images = []
if image_root.exists():
    images = sorted(
        [p for p in image_root.rglob("*") if p.is_file()],
        key=lambda p: natural_key(p.relative_to(image_root)),
    )

if images:
    n = min(n_requested, len(images))
    if n == 1:
        picked = [images[0]]
    else:
        indexes = sorted({
            round(i * (len(images) - 1) / (n - 1))
            for i in range(n)
        })
        picked = [images[i] for i in indexes]
else:
    picked = []

sample_list.write_text(
    "\n".join(p.relative_to(root).as_posix() for p in picked) + ("\n" if picked else ""),
    encoding="utf-8",
)

with sample_manifest.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["sample_id", "relative_path", "size_bytes", "sha256"])

    for idx, path in enumerate(picked, start=1):
        digest = hashlib.sha256()

        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)

        writer.writerow([
            idx,
            path.relative_to(root).as_posix(),
            path.stat().st_size,
            digest.hexdigest(),
        ])

large_files = []

for path in root.rglob("*"):
    if not path.is_file():
        continue

    rel = path.relative_to(root)

    if ".git" in rel.parts:
        continue

    if path.stat().st_size > max_bytes:
        large_files.append((rel.as_posix(), path.stat().st_size))

large_files.sort(key=lambda x: x[1], reverse=True)

with large_manifest.open("w", encoding="utf-8") as f:
    f.write("relative_path\tsize_bytes\tsize_mb\n")

    for rel, size in large_files:
        f.write(f"{rel}\t{size}\t{size / 1024 / 1024:.2f}\n")

begin = "# BEGIN ForearmUS GitHub publishing filter"
end = "# END ForearmUS GitHub publishing filter"

block_lines = [
    begin,
    "# Python environments and caches",
    ".venv*/",
    "__pycache__/",
    "*.py[cod]",
    ".ipynb_checkpoints/",
    ".cache/",
    "",
    "# Archives are intentionally excluded",
    "*.zip",
    "*.ZIP",
    "",
    "# Full ultrasound image set is excluded; exactly 100 images are force-added by the publishing script",
    "/coco_data/images/**",
    "",
    "# Files above GitHub's practical non-LFS size threshold",
]

for rel, _ in large_files:
    block_lines.append("/" + rel)

block_lines.append(end)
block = "\n".join(block_lines) + "\n"

old = gitignore.read_text(encoding="utf-8") if gitignore.exists() else ""

pattern = re.compile(
    re.escape(begin) + r".*?" + re.escape(end) + r"\n?",
    flags=re.DOTALL,
)

if pattern.search(old):
    new = pattern.sub(block, old)
else:
    new = old.rstrip() + ("\n\n" if old.strip() else "") + block

gitignore.write_text(new, encoding="utf-8")

notice.write_text(
    "# ForearmUS repository data policy\n\n"
    f"This repository contains a deterministic sample of **{len(picked)}** images "
    "from `coco_data/images`, rather than the complete image collection.\n\n"
    "The exact source paths, byte sizes, and SHA-256 hashes are recorded in "
    "`COCO_IMAGE_SAMPLE_MANIFEST.csv`.\n\n"
    "All `.zip` archives and files larger than the configured GitHub threshold "
    "are excluded from the repository. Their paths are listed in "
    "`GIT_EXCLUDED_LARGE_FILES.tsv`.\n",
    encoding="utf-8",
)

print(f"Images available: {len(images)}")
print(f"Images selected:  {len(picked)}")
print(f"Large files excluded (> {max_bytes // 1024 // 1024} MB): {len(large_files)}")
PY

echo
echo "=== DATA SUBSET ==="
wc -l GIT_SAMPLE_IMAGES.txt || true
echo "First selected images:"
head -10 GIT_SAMPLE_IMAGES.txt || true

echo
echo "=== LARGE FILES EXCLUDED ==="
head -20 GIT_EXCLUDED_LARGE_FILES.tsv || true

# Clear any partial staging left by the failed prior attempt.
git rm -r --cached --ignore-unmatch . >/dev/null 2>&1 || true

# Add all allowed files, then explicitly force-add the selected images.
git add -A

while IFS= read -r image; do
  [ -n "$image" ] || continue
  git add -f -- "$image"
done < GIT_SAMPLE_IMAGES.txt

echo
echo "=== STAGED FILE COUNT ==="
git diff --cached --name-only | wc -l

echo
echo "=== STAGED PREVIEW ==="
git status --short | sed -n '1,180p'

if git diff --cached --quiet; then
  echo "ERROR: nothing was staged."
  exit 1
fi

git commit -m "Initial ForearmUS code, results, statistics, and 100-image subset"

# Merge a possible README or initial commit created on GitHub.
if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
  echo
  echo "Remote branch exists; merging it before push..."
  git fetch origin "$BRANCH"

  if ! git merge --allow-unrelated-histories --no-edit "origin/$BRANCH"; then
    echo
    echo "ERROR: merge conflict with remote branch."
    echo "Resolve it manually, then run:"
    echo "  cd $ROOT"
    echo "  git add -A"
    echo "  git commit"
    echo "  git push -u origin $BRANCH"
    exit 1
  fi
fi

echo
echo "=== PUSHING ==="
git push -u origin "$BRANCH"

echo
echo "============================================================"
echo "DONE"
echo "Repository: https://github.com/cataug/ForearmUS"
echo "Tracked sample images: $(wc -l < GIT_SAMPLE_IMAGES.txt)"
echo "============================================================"
