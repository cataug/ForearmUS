#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/home/tahiti/uzi"
REMOTE="git@github.com:cataug/ForearmUS.git"
BRANCH="main"
LFS_LIMIT_MB=90

cd "$ROOT"

export GIT_SSH_COMMAND="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new"

echo "============================================================"
echo "FOREARMUS: FULL GIT PUSH VIA SSH"
echo "root:   $ROOT"
echo "remote: $REMOTE"
echo "branch: $BRANCH"
echo "time:   $(date '+%F %T')"
echo "============================================================"
echo
echo "WARNING: every non-.git file will be added, including data,"
echo "runs, visualizations, checkpoints, logs, and statistics."
echo

# Verify GitHub SSH access before preparing a commit.
if ! git ls-remote "$REMOTE" >/dev/null 2>&1; then
  echo "ERROR: GitHub SSH authentication failed for $REMOTE"
  echo "Check with: ssh -T git@github.com"
  exit 1
fi

# Initialize repository if needed.
if [ ! -d ".git" ]; then
  git init -b "$BRANCH"
else
  git branch -M "$BRANCH"
fi

# Set local identity only when not already configured.
if [ -z "$(git config user.name || true)" ]; then
  git config user.name "Ivan Ivan"
fi

if [ -z "$(git config user.email || true)" ]; then
  git config user.email "catauggie@gmail.com"
fi

# Configure SSH remote.
if git remote get-url origin >/dev/null 2>&1; then
  git remote set-url origin "$REMOTE"
else
  git remote add origin "$REMOTE"
fi

# Build a complete file inventory.
find . \
  -path "./.git" -prune -o \
  -type f -printf '%s\t%p\n' \
  | sort -nr \
  > REPOSITORY_FILE_MANIFEST.tsv

TOTAL_BYTES="$(du -sb --exclude=.git . | awk '{print $1}')"
TOTAL_GB="$(awk -v b="$TOTAL_BYTES" 'BEGIN {printf "%.2f", b/1024/1024/1024}')"

echo "Total project size: ${TOTAL_GB} GB"
echo

# Detect large files before staging.
mapfile -d '' LARGE_FILES < <(
  find . \
    -path "./.git" -prune -o \
    -type f -size +"${LFS_LIMIT_MB}"M -print0
)

if [ "${#LARGE_FILES[@]}" -gt 0 ]; then
  echo "Large files above ${LFS_LIMIT_MB} MB: ${#LARGE_FILES[@]}"
  printf '%s\n' "${LARGE_FILES[@]}" | sed 's#^\./##' | head -100

  if ! git lfs version >/dev/null 2>&1; then
    echo
    echo "ERROR: git-lfs is required because large files were found."
    echo "Install it, then rerun this script:"
    echo "  sudo apt-get update && sudo apt-get install -y git-lfs"
    exit 1
  fi

  git lfs install --local

  echo
  echo "Tracking large files through Git LFS..."
  for file in "${LARGE_FILES[@]}"; do
    relative="${file#./}"
    git lfs track "$relative"
  done
else
  echo "No files larger than ${LFS_LIMIT_MB} MB found."
fi

# Force-add everything, including files ignored by an existing .gitignore.
git add -f -A

echo
echo "========== STAGED FILES =========="
git status --short | sed -n '1,250p'
echo "=================================="

if git diff --cached --quiet; then
  echo "Nothing new to commit."
else
  git commit -m "Initial full ForearmUS project snapshot $(date '+%F %T')"
fi

# Merge existing remote main safely, for example a README created on GitHub.
if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
  echo
  echo "Remote branch exists; fetching and merging it..."
  git fetch origin "$BRANCH"

  if ! git merge --allow-unrelated-histories --no-edit "origin/$BRANCH"; then
    echo
    echo "ERROR: merge conflict with remote $BRANCH."
    echo "Resolve conflicts, then run:"
    echo "  cd $ROOT"
    echo "  git add -A"
    echo "  git commit"
    echo "  git push -u origin $BRANCH"
    exit 1
  fi
fi

echo
echo "========== PUSHING =========="
git push -u origin "$BRANCH"

echo
echo "============================================================"
echo "DONE"
echo "Repository: https://github.com/cataug/ForearmUS"
echo "Git LFS files:"
git lfs ls-files || true
echo "============================================================"
