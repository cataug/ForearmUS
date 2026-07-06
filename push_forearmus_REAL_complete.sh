#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/home/tahiti/uzi"
REMOTE="git@github.com:cataug/ForearmUS.git"
BRANCH="main"
SAMPLE_N=100
MAX_MB=95

cd "$ROOT"

export ROOT REMOTE BRANCH SAMPLE_N MAX_MB
export GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new"

echo "============================================================"
echo "FOREARMUS — REAL COMPLETE PUSH"
echo "Everything included except:"
echo "  - archives"
echo "  - raw coco_data/images except ${SAMPLE_N} samples"
echo "  - virtual environments/caches"
echo "  - individual files >= ${MAX_MB} MB"
echo "============================================================"

echo "[1/7] Checking SSH access..."
timeout 30 git ls-remote "$REMOTE" >/dev/null
echo "SSH OK."

echo "[2/7] Preparing Git..."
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

echo "[3/7] Building exact include list..."

python3 - <<'PY'
from __future__ import annotations

import csv
import hashlib
import os
import re
from pathlib import Path

root = Path(os.environ["ROOT"]).resolve()
sample_n = int(os.environ["SAMPLE_N"])
max_bytes = int(os.environ["MAX_MB"]) * 1024 * 1024

raw_images = root / "coco_data" / "images"

def natural_key(value):
    return [
        int(x) if x.isdigit() else x.lower()
        for x in re.split(r"(\d+)", str(value))
    ]

def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

# Select deterministic image subset.
all_images = []
if raw_images.exists():
    all_images = sorted(
        [p for p in raw_images.rglob("*") if p.is_file()],
        key=lambda p: natural_key(p.relative_to(raw_images)),
    )

picked = []
if all_images:
    count = min(sample_n, len(all_images))
    indices = sorted({
        round(i * (len(all_images) - 1) / max(count - 1, 1))
        for i in range(count)
    })
    picked = [all_images[i] for i in indices]

picked_rel = {p.relative_to(root).as_posix() for p in picked}

(root / "GIT_SAMPLE_IMAGES.txt").write_text(
    "\n".join(sorted(picked_rel)) + ("\n" if picked_rel else ""),
    encoding="utf-8",
)

with (root / "COCO_IMAGE_SAMPLE_MANIFEST.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["sample_id", "relative_path", "size_bytes", "sha256"])
    for i, path in enumerate(picked, start=1):
        writer.writerow([
            i,
            path.relative_to(root).as_posix(),
            path.stat().st_size,
            sha256(path),
        ])

# Only these directory names are ignored completely.
skip_dirs = {
    ".git",
    ".venv",
    ".venv_a100",
    "__pycache__",
    ".cache",
    ".ipynb_checkpoints",
}

archive_exts = {
    ".zip", ".7z", ".rar", ".tar", ".gz", ".bz2", ".xz",
}

included = {}
omitted = []

for current, dirs, files in os.walk(root):
    current = Path(current)
    rel_dir = current.relative_to(root)

    dirs[:] = [d for d in dirs if d not in skip_dirs]

    for name in files:
        path = current / name
        rel = path.relative_to(root).as_posix()

        # Raw images are handled separately.
        if rel.startswith("coco_data/images/"):
            if rel in picked_rel:
                pass
            else:
                omitted.append((rel, "raw_image_not_in_100_sample", path.stat().st_size))
                continue

        try:
            size = path.stat().st_size
        except OSError:
            omitted.append((rel, "stat_error", ""))
            continue

        if path.suffix.lower() in archive_exts:
            omitted.append((rel, "archive", size))
            continue

        if size >= max_bytes:
            omitted.append((rel, f"file_ge_{max_bytes // 1024 // 1024}_MB", size))
            continue

        included[rel] = size

# Ensure selected images are included if they are below the GitHub-safe limit.
for rel in sorted(picked_rel):
    path = root / rel
    if path.exists() and path.stat().st_size < max_bytes:
        included[rel] = path.stat().st_size

# Repository policy and manifests.
(root / "DATASET_SUBSET_NOTICE.md").write_text(
    "# ForearmUS repository contents\n\n"
    "This repository contains all code, experiment outputs, logs, statistics, "
    "tables, figures, qualitative predictions, and model-related files that "
    "fit normal GitHub limits.\n\n"
    f"Only {len(picked_rel)} deterministic raw images are retained from "
    "`coco_data/images`; the remaining source images are omitted.\n\n"
    "Archives and files at or above the GitHub non-LFS size limit are omitted. "
    "The complete omission list is stored in `GIT_OMITTED_FILES.tsv`.\n",
    encoding="utf-8",
)

with (root / "GIT_OMITTED_FILES.tsv").open("w", encoding="utf-8") as f:
    f.write("relative_path\treason\tsize_bytes\tsize_mb\n")
    for rel, reason, size in sorted(omitted, key=lambda x: natural_key(x[0])):
        try:
            f.write(f"{rel}\t{reason}\t{size}\t{float(size)/1024/1024:.3f}\n")
        except Exception:
            f.write(f"{rel}\t{reason}\t{size}\t\n")

mandatory = [
    ".gitignore",
    "DATASET_SUBSET_NOTICE.md",
    "GIT_SAMPLE_IMAGES.txt",
    "COCO_IMAGE_SAMPLE_MANIFEST.csv",
    "GIT_OMITTED_FILES.tsv",
]

for rel in mandatory:
    path = root / rel
    if path.exists() and path.stat().st_size < max_bytes:
        included[rel] = path.stat().st_size

with (root / "GIT_INCLUDED_FILES.tsv").open("w", encoding="utf-8") as f:
    f.write("relative_path\tsize_bytes\tsize_mb\n")
    for rel, size in sorted(included.items(), key=lambda x: natural_key(x[0])):
        f.write(f"{rel}\t{size}\t{size/1024/1024:.3f}\n")

included["GIT_INCLUDED_FILES.tsv"] = (root / "GIT_INCLUDED_FILES.tsv").stat().st_size

with (root / "GIT_FILES_TO_ADD.nul").open("wb") as f:
    for rel in sorted(included, key=natural_key):
        f.write(rel.encode("utf-8"))
        f.write(b"\0")

def count_prefix(prefix):
    return sum(1 for rel in included if rel.startswith(prefix))

total_bytes = sum(included.values())

print()
print("========== REAL INCLUDE SUMMARY ==========")
print(f"Selected files total:      {len(included)}")
print(f"Selected total size:       {total_bytes / 1024 / 1024 / 1024:.2f} GB")
print(f"STATS files:               {count_prefix('STATS/')}")
print(f"runs_* files:              {sum(1 for r in included if r.startswith('runs_'))}")
print(f"logs_runs files:           {count_prefix('logs_runs/')}")
print(f"coco_data files:           {count_prefix('coco_data/')}")
print(f"models files:              {count_prefix('models/')}")
print(f"Sample raw images:         {sum(1 for r in included if r.startswith('coco_data/images/'))}")
print(f"Omitted files recorded:    {len(omitted)}")
print("==========================================")
PY

echo
echo "[4/7] Unstaging any broken previous attempt..."
git reset >/dev/null

echo "[5/7] Force-adding every selected file, with progress..."

python3 - <<'PY'
import os
import subprocess
from pathlib import Path

root = Path(os.environ["ROOT"])
paths = [
    x.decode("utf-8")
    for x in (root / "GIT_FILES_TO_ADD.nul").read_bytes().split(b"\0")
    if x
]

batch = 150
total = len(paths)

for start in range(0, total, batch):
    current = paths[start:start + batch]
    subprocess.run(
        ["git", "add", "-f", "--", *current],
        cwd=root,
        check=True,
    )
    done = min(start + batch, total)
    print(f"  added {done}/{total} files", flush=True)
PY

echo
echo "[6/7] Verifying what is actually staged..."

echo "Total staged:"
git diff --cached --name-only | wc -l

echo "STATS staged:"
git diff --cached --name-only -- 'STATS/**' | wc -l

echo "runs staged:"
git diff --cached --name-only -- 'runs_*/**' | wc -l

echo "logs staged:"
git diff --cached --name-only -- 'logs_runs/**' | wc -l

echo "models staged:"
git diff --cached --name-only -- 'models/**' | wc -l

echo "raw sample images staged:"
git diff --cached --name-only -- 'coco_data/images/**' | wc -l

echo
git status --short | sed -n '1,160p'

if git diff --cached --quiet; then
    echo "ERROR: staged area is empty. Do not push."
    exit 1
fi

echo
echo "[7/7] Committing and pushing..."

git commit -m "Add complete ForearmUS code, runs, models, stats, logs, and visuals"

if ! git push --progress -u origin "$BRANCH"; then
    echo
    echo "Remote branch has a separate history; merging it now..."
    git fetch origin "$BRANCH"
    git merge --allow-unrelated-histories --no-edit "origin/$BRANCH"
    git push --progress -u origin "$BRANCH"
fi

echo
echo "============================================================"
echo "DONE"
echo "Repo: https://github.com/cataug/ForearmUS"
echo "See GIT_INCLUDED_FILES.tsv for every pushed file."
echo "See GIT_OMITTED_FILES.tsv for every skipped file."
echo "============================================================"
