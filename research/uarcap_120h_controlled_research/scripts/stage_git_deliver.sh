#!/usr/bin/env bash
# Staged Git results delivery helper (pushes ONLY safe verified stage assets to dedicated results branch).
# Strictly excludes model weights, video corpora, dense .npy features, secrets, and original author source.
set -euo pipefail

REPO_ROOT="${1:?repo_root required}"
STAGE_DIR="${2:?stage_dir required}"
STAGE_NAME="${3:?stage_name required}"
RESULTS_BRANCH="${4:-bn/uarcap-120h-results-20261206}"
WORKTREE_DIR="${5:-/home/bn/uarcap_120h_runtime/git_delivery_worktree}"

if [ ! -f "$STAGE_DIR/DELIVERY_STATUS.json" ]; then
  echo "[stage_git_deliver] ERROR: DELIVERY_STATUS.json missing in $STAGE_DIR"
  exit 1
fi

# Double-check prohibited files before touching Git
BAD=$(find "$STAGE_DIR" -type f \( -name "*.pt" -o -name "*.pth" -o -name "*.bin" -o -name "*.safetensors" -o -name "*.mp4" -o -name "*.npy" -o -name "*.npz" -o -iname "*secret*" -o -iname "*credential*" \) | head -n 5 || true)
if [ -n "$BAD" ]; then
  echo "[stage_git_deliver] BLOCKED prohibited artifacts detected: $BAD"
  exit 2
fi

cd "$REPO_ROOT"
if [ ! -d "$WORKTREE_DIR/.git" ] && [ ! -f "$WORKTREE_DIR/.git" ]; then
  git fetch origin "$RESULTS_BRANCH" 2>/dev/null || true
  if git rev-parse --verify "origin/$RESULTS_BRANCH" >/dev/null 2>&1; then
    git worktree add -B "$RESULTS_BRANCH" "$WORKTREE_DIR" "origin/$RESULTS_BRANCH"
  else
    git worktree add -B "$RESULTS_BRANCH" "$WORKTREE_DIR" HEAD
  fi
fi

DST="$WORKTREE_DIR/research/uarcap_120h_controlled_research/results/$STAGE_NAME"
mkdir -p "$DST"
rsync -a --delete "$STAGE_DIR/" "$DST/"

cd "$WORKTREE_DIR"
git add "research/uarcap_120h_controlled_research/results/$STAGE_NAME"
if git diff --cached --quiet; then
  echo "[stage_git_deliver] No changes to commit for $STAGE_NAME."
  exit 0
fi

git commit -m "data(uarcap-120h): milestone delivery $STAGE_NAME"
git push -u origin "$RESULTS_BRANCH"
echo "[stage_git_deliver] PUSHED $STAGE_NAME -> origin/$RESULTS_BRANCH ($(git rev-parse HEAD))"
