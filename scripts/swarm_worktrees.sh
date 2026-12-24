#!/usr/bin/env bash
# Worktree manager for parallel researchers.
#   swarm_worktrees.sh create [--base <ref>] <name1> [name2 ...]
#   swarm_worktrees.sh list
#   swarm_worktrees.sh clean [name|all]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# Prefer git common dir parent in case invoked from a linked worktree
COMMON="$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
if [ -n "$COMMON" ]; then ROOT="$(cd "$(dirname "$COMMON")" && pwd)"; fi
WT_DIR="$ROOT/.worktrees"

usage() {
  echo "Usage: $0 create [--base <ref>] <name1> [name2 ...] | list | clean [name|all]" >&2
  exit 2
}

cmd="${1:-}"; shift || true

case "$cmd" in
  create)
    BASE="research/integration"
    if [ "${1:-}" = "--base" ]; then BASE="${2:?--base needs a ref}"; shift 2; fi
    [ "$#" -ge 1 ] || usage
    mkdir -p "$WT_DIR"
    for name in "$@"; do
      path="$WT_DIR/$name"
      branch="exp/$name"
      if [ -e "$path" ]; then
        echo "exists: $path (run clean $name first)" >&2
        exit 1
      fi
      git -C "$ROOT" worktree add -B "$branch" "$path" "$BASE" >/dev/null
      if [ -e "$ROOT/models" ]; then ln -sfn "$ROOT/models" "$path/models"; fi
      if [ -e "$ROOT/.research" ]; then ln -sfn "$ROOT/.research" "$path/.research"; fi
      (cd "$path" && cmake -B build -DCMAKE_BUILD_TYPE=Release >/dev/null 2>&1)
      echo "CREATED $name -> $path (branch $branch, base $BASE)"
    done
    ;;
  list)
    git -C "$ROOT" worktree list
    ;;
  clean)
    target="${1:-}"
    [ -n "$target" ] || usage
    if [ "$target" = "all" ]; then
      names=""
      if [ -d "$WT_DIR" ]; then
        for d in "$WT_DIR"/*; do [ -e "$d" ] && names="$names $(basename "$d")"; done
      fi
    else
      names="$target"
    fi
    for name in $names; do
      path="$WT_DIR/$name"
      if [ -e "$path" ]; then
        git -C "$ROOT" worktree remove --force --force "$path" >/dev/null 2>&1 || rm -rf "$path"
      fi
      echo "CLEANED $name"
    done
    git -C "$ROOT" worktree prune >/dev/null 2>&1 || true
    ;;
  *)
    usage
    ;;
esac
