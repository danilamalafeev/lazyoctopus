#!/usr/bin/env bash
# W6 track 1: multi-slot resident pool + forkable in-RAM LRU prefix cache +
# decoupled non-blocking HTTP/SSE verification (v1 + v2, base + MTP + tokenizer).
# Exit 0 = PASS. Run via the single-GPU bench daemon probe suite only.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
exec python3 "$ROOT/scripts/test_serve_multislot.py" "$@"
