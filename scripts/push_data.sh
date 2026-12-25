#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3"
fi

echo "Running daily NSE sync..."
"$PYTHON_BIN" scripts/run_daily.py

WORKTREE_DIR="/tmp/nse_ad_data_worktree"
rm -rf "$WORKTREE_DIR"
git worktree prune

if git ls-remote --exit-code --heads origin data >/dev/null 2>&1; then
  git fetch origin data
  git worktree add -B data "$WORKTREE_DIR" origin/data
else
  git worktree add --orphan -b data "$WORKTREE_DIR"
  (cd "$WORKTREE_DIR" && git reset)
fi

mkdir -p "$WORKTREE_DIR/data"
cp -r data/processed "$WORKTREE_DIR/data/" 2>/dev/null || true
cp -r data/reference "$WORKTREE_DIR/data/" 2>/dev/null || true

(
  cd "$WORKTREE_DIR"
  git add -f data/processed data/reference
  if git diff --cached --quiet; then
    echo "No new data changes to push."
  else
    git commit -m "Update NSE EOD data ($(date -u +'%Y-%m-%d'))"
    git push origin data
  fi
)

git worktree remove --force "$WORKTREE_DIR" 2>/dev/null || rm -rf "$WORKTREE_DIR"
git worktree prune
