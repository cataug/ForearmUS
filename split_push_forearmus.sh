#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/home/tahiti/uzi"
REMOTE="git@github.com:cataug/ForearmUS.git"
BRANCH="main"
SAMPLE_N=100
MAX_FILE_MB=95
TARGET_BATCH_MB=350

cd "$ROOT"

export ROOT REMOTE BRANCH SAMPLE_N MAX_FILE_MB TARGET_BATCH_MB
export GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new"

echo "============================================================"
echo "FOREARMUS: SPLIT PUSH"
echo "Everything retained except archives, environments,"
echo "unselected raw images, and files >= ${MAX_FILE_MB} MB."
echo "Push target per commit: ~${TARGET_BATCH_MB} MB"
echo "============================================================"

echo "[1/6] Checking SSH..."
timeout 30 git ls-remote "$REMOTE" >/dev/null
echo "SSH OK"

echo "[2/6] Preserving failed local mega-commit..."
if git rev-parse --verify HEAD >/dev/null 2>&1; then
    BACKUP_BRANCH="backup/pack-rejected-$(date +%Y%m%d_%H%M%S)"
    git branch "$BACKUP_BRANCH" HEAD
    echo "Saved local backup branch: $BACKUP_BRANCH"
fi

echo "[3/6] Resetting only local main to GitHub state..."
git fetch origin "$BRANCH"

if ! git show-ref --verify --quiet "refs/remotes/origin/$BRANCH"; then
    echo "ERROR: remote branch origin/$BRANCH was not found."
    exit 1
fi

# Mixed reset preserves all real files in /home/tahiti/uzi.
git reset --mixed "origin/$BRANCH"

# Prevent background git gc warnings from interrupting the batch process.
rm -f .git/gc.log
git config gc.auto 0

echo "[4/6] Building exact manifest and split batches..."

python3 - <<'PY'
from __future__ import annotations

import csv
import os
import re
from pathlib import Path

root = Path(os.environ["ROOT"]).resolve()
sample_n = int(os.environ["SAMPLE_N"])
max_bytes = int(os.environ["MAX_FILE_MB"]) * 1024 * 1024
target_bytes = int(os.environ["TARGET_BATCH_MB"]) * 1024 * 1024

batch_dir = root / "GIT_PUSH_BATCHES"
batch_dir.mkdir(exist_ok=True)

for old in batch_dir.glob("*"):
    if old.is_file():
        old.unlink()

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

def natural_key(text):
    return [
        int(x) if x.isdigit() else x.lower()
        for x in re.split(r"(\d+)", str(text))
    ]

def category(rel: str) -> str:
    if rel.startswith("STATS/"):
        return "01_STATS"
    if rel.startswith("logs_runs/"):
        return "02_LOGS"
    if rel.startswith("runs_"):
        return "03_RUNS"
    if rel.startswith("models/"):
        return "04_MODELS"
    if rel.startswith("coco_data/"):
        return "05_DATA_METADATA"
    return "00_CODE_AND_ROOT"

# ---- deterministic sample of exactly 100 raw images ----
image_root = root / "coco_data" / "images"
all_images = []

if image_root.exists():
    all_images = sorted(
        [p for p in image_root.rglob("*") if p.is_file()],
        key=lambda p: natural_key(p.relative_to(image_root)),
    )

selected_images = []

if all_images:
    n = min(sample_n, len(all_images))
    indices = sorted({
        round(i * (len(all_images) - 1) / max(n - 1, 1))
        for i in range(n)
    })
    selected_images = [all_images[i] for i in indices]

selected_rel = {
    p.relative_to(root).as_posix()
    for p in selected_images
}

(root / "GIT_SAMPLE_IMAGES.txt").write_text(
    "\n".join(sorted(selected_rel)) + ("\n" if selected_rel else ""),
    encoding="utf-8",
)

with (root / "COCO_IMAGE_SAMPLE_MANIFEST.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["sample_id", "relative_path", "size_bytes"])

    for i, path in enumerate(selected_images, 1):
        writer.writerow([
            i,
            path.relative_to(root).as_posix(),
            path.stat().st_size,
        ])

included = {}
omitted = []

for current, dirs, files in os.walk(root):
    current = Path(current)
    rel_dir = current.relative_to(root)

    dirs[:] = [d for d in dirs if d not in skip_dirs]

    # Raw images are injected separately from selected_rel.
    if rel_dir.as_posix() == "coco_data/images":
        dirs[:] = []
        continue

    for name in files:
        path = current / name
        rel = path.relative_to(root).as_posix()

        if rel.startswith("GIT_PUSH_BATCHES/"):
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

# Inject selected raw images.
for rel in selected_rel:
    path = root / rel
    if path.exists() and path.stat().st_size < max_bytes:
        included[rel] = path.stat().st_size

# Add audit files to the repository.
notice = root / "DATASET_SUBSET_NOTICE.md"
notice.write_text(
    "# ForearmUS repository contents\n\n"
    "This repository contains code, experiment outputs, statistics, logs, "
    "tables, visualizations, qualitative results, and model-related files "
    "under the GitHub non-LFS file threshold.\n\n"
    f"Only {len(selected_rel)} deterministic files from `coco_data/images` "
    "are included as raw source-image examples.\n\n"
    "Archives, environments, full raw imaging data, and files too large for "
    "ordinary GitHub push are listed in `GIT_SPLIT_PUSH_OMITTED.tsv`.\n",
    encoding="utf-8",
)

with (root / "GIT_SPLIT_PUSH_OMITTED.tsv").open("w", encoding="utf-8") as f:
    f.write("relative_path\treason\tsize_bytes\tsize_mb\n")
    for rel, reason, size in sorted(omitted, key=lambda z: natural_key(z[0])):
        try:
            f.write(f"{rel}\t{reason}\t{size}\t{float(size)/1024/1024:.3f}\n")
        except Exception:
            f.write(f"{rel}\t{reason}\t{size}\t\n")

for rel in [
    "GIT_SAMPLE_IMAGES.txt",
    "COCO_IMAGE_SAMPLE_MANIFEST.csv",
    "DATASET_SUBSET_NOTICE.md",
    "GIT_SPLIT_PUSH_OMITTED.tsv",
]:
    p = root / rel
    if p.exists():
        included[rel] = p.stat().st_size

# Build category-ordered batches below GitHub pack threshold.
ordered = sorted(
    included.items(),
    key=lambda z: (category(z[0]), natural_key(z[0])),
)

batches = []
current = []
current_bytes = 0

for rel, size in ordered:
    if current and current_bytes + size > target_bytes:
        batches.append((current, current_bytes))
        current = []
        current_bytes = 0

    current.append((rel, size))
    current_bytes += size

if current:
    batches.append((current, current_bytes))

# Write all manifests.
with (root / "GIT_SPLIT_PUSH_INCLUDED.tsv").open("w", encoding="utf-8") as f:
    f.write("relative_path\tcategory\tsize_bytes\tsize_mb\n")
    for rel, size in ordered:
        f.write(f"{rel}\t{category(rel)}\t{size}\t{size/1024/1024:.3f}\n")

included_manifest = root / "GIT_SPLIT_PUSH_INCLUDED.tsv"
included["GIT_SPLIT_PUSH_INCLUDED.tsv"] = included_manifest.stat().st_size

summary_rows = []

for i, (items, total) in enumerate(batches, 1):
    stem = f"batch_{i:03d}"

    with (batch_dir / f"{stem}.nul").open("wb") as f:
        for rel, _ in items:
            f.write(rel.encode("utf-8"))
            f.write(b"\0")

    cats = {}
    for rel, size in items:
        cats[category(rel)] = cats.get(category(rel), 0) + size

    with (batch_dir / f"{stem}.txt").open("w", encoding="utf-8") as f:
        f.write(f"batch={i}\n")
        f.write(f"files={len(items)}\n")
        f.write(f"bytes={total}\n")
        f.write(f"mb={total/1024/1024:.2f}\n")
        for cat, size in sorted(cats.items()):
            f.write(f"{cat}={size/1024/1024:.2f} MB\n")

    summary_rows.append({
        "batch": i,
        "files": len(items),
        "size_mb": total / 1024 / 1024,
        "categories": ", ".join(sorted(cats)),
    })

with (root / "GIT_SPLIT_PUSH_BATCHES.tsv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["batch", "files", "size_mb", "categories"], delimiter="\t")
    writer.writeheader()
    writer.writerows(summary_rows)

print()
print("========== SPLIT PUSH PLAN ==========")
print(f"Files selected:        {len(included)}")
print(f"Total selected size:   {sum(included.values()) / 1024 / 1024 / 1024:.2f} GB")
print(f"STATS files:           {sum(1 for p in included if p.startswith('STATS/'))}")
print(f"runs_* files:          {sum(1 for p in included if p.startswith('runs_'))}")
print(f"logs_runs files:       {sum(1 for p in included if p.startswith('logs_runs/'))}")
print(f"models files:          {sum(1 for p in included if p.startswith('models/'))}")
print(f"sample source images:  {sum(1 for p in included if p.startswith('coco_data/images/'))}")
print(f"Batches to push:       {len(batches)}")
print("=====================================")

for row in summary_rows:
    print(
        f"batch {row['batch']:03d}: "
        f"{row['files']:5d} files | {row['size_mb']:7.1f} MB | {row['categories']}"
    )
PY

echo
cat GIT_SPLIT_PUSH_BATCHES.tsv
echo

echo "[5/6] Staging, committing, and pushing chunks..."

for manifest in GIT_PUSH_BATCHES/batch_*.nul; do
    batch_name="$(basename "$manifest" .nul)"
    batch_info="GIT_PUSH_BATCHES/${batch_name}.txt"

    echo
    echo "============================================================"
    echo "PROCESSING: $batch_name"
    cat "$batch_info"
    echo "============================================================"

    python3 - "$manifest" <<'PY'
import subprocess
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
root = Path("/home/tahiti/uzi")

paths = [
    x.decode("utf-8")
    for x in manifest.read_bytes().split(b"\0")
    if x
]

chunk = 120

for start in range(0, len(paths), chunk):
    part = paths[start:start + chunk]

    subprocess.run(
        ["git", "add", "-f", "--", *part],
        cwd=root,
        check=True,
    )

    done = min(start + chunk, len(paths))
    print(f"  staged {done}/{len(paths)}", flush=True)
PY

    if git diff --cached --quiet; then
        echo "$batch_name contains no new changes; skipping."
        continue
    fi

    git commit -m "ForearmUS artifacts ${batch_name}"

    echo "Pushing $batch_name..."
    git push --progress -u origin "$BRANCH"
done

echo
echo "[6/6] Final verification..."
echo "Remote branch:"
git log --oneline -5

echo
echo "Tracked STATS:"
git ls-files 'STATS/**' | wc -l

echo "Tracked runs:"
git ls-files 'runs_*/**' | wc -l

echo "Tracked logs:"
git ls-files 'logs_runs/**' | wc -l

echo "Tracked models:"
git ls-files 'models/**' | wc -l

echo "Tracked sample images:"
git ls-files 'coco_data/images/**' | wc -l

echo
echo "DONE: https://github.com/cataug/ForearmUS"
echo "Included files: GIT_SPLIT_PUSH_INCLUDED.tsv"
echo "Skipped files:  GIT_SPLIT_PUSH_OMITTED.tsv"
