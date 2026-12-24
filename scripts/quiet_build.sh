#!/usr/bin/env bash
# Context-hygiene build wrapper for Ternary Metal Engine.
# On success prints ONLY: BUILD_OK (<elapsed>s)
# On failure prints ONLY the first 45 lines of compiler/linker errors (+ 2 context lines) and exits non-zero.
set -uo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT" || exit 1

if [ ! -f build/CMakeCache.txt ]; then
  cmake -B build -DCMAKE_BUILD_TYPE=Release >/dev/null 2>&1 || {
    echo "BUILD_FAIL (cmake configure failed; run cmake -B build -DCMAKE_BUILD_TYPE=Release manually)"
    exit 1
  }
fi

LOG="$(mktemp "${TMPDIR:-/tmp}/quiet_build.XXXXXX")"
START="$(python3 -c 'import time; print(time.time())')"

if cmake --build build -j4 >"$LOG" 2>&1; then
  END="$(python3 -c 'import time; print(time.time())')"
  ELAPSED="$(python3 -c "print(f'{$END-$START:.2f}')")"
  echo "BUILD_OK (${ELAPSED}s)"
  rm -f "$LOG"
  exit 0
else
  RC=$?
  python3 - "$LOG" <<'PY'
import sys
path = sys.argv[1]
try:
    lines = open(path, 'r', errors='replace').read().splitlines()
except OSError:
    lines = []
keys = ('error:', 'fatal error:', 'Undefined symbols')
selected = []
last_added = -2
for i, line in enumerate(lines):
    if any(k in line for k in keys):
        lo, hi = max(0, i - 2), min(len(lines), i + 3)
        if lo > last_added + 1:
            selected.append("...")
        for j in range(lo, hi):
            if j > last_added:
                selected.append(lines[j])
                last_added = j
if not selected:
    selected = lines[-45:]
for line in selected[:45]:
    print(line)
PY
  rm -f "$LOG"
  exit "$RC"
fi
