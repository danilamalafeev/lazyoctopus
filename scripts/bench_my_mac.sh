#!/usr/bin/env bash
# bench_my_mac.sh — zero-dependency reproducible benchmark row for Ternary Metal Engine.
#
# One command for community Apple Silicon (M5 / M5 Pro / M5 Max / M5 Ultra) owners:
#   ./scripts/bench_my_mac.sh
#
# stdout: a single copy-pasteable Markdown table row (the only stdout line).
# stderr: progress, diagnostics, setup instructions on error.
# JSON:   ${TMPDIR:-/tmp}/ternary_bench_result.json (override with BENCH_MY_MAC_JSON=...).
#
# Requirements: bash 3.2+ (macOS default), standard macOS tools only
# (sysctl, system_profiler, sw_vers, awk, sed, grep, /usr/bin/time, pkill).
# No Python or pip packages are required at runtime. The benchmark mirrors
# Stage 10 daemon suites (scripts/bench_daemon.py) and uses the exact same
# deterministic prompt id formula:
#   ids[i] = ((i * 1103515245 + 12345) % 50000) + 100
#
# NOTE: If you are developing inside the repo with the single-GPU bench daemon
# active, submit through the daemon instead of running GPU binaries directly.
# This script is intended for release/community users on their own Mac.
#
# Env overrides (optional):
#   BENCH_MY_MAC_TIMEOUT  per-benchmark timeout in seconds (default 900)
#   BENCH_MY_MAC_JSON     JSON output path (default ${TMPDIR:-/tmp}/ternary_bench_result.json)

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT" || { printf '%s\n' "[bench_my_mac] ERROR: cannot cd to repo root $ROOT" >&2; exit 1; }

usage() {
  cat <<'EOF'
Usage: ./scripts/bench_my_mac.sh [-h|--help]

Runs the reproducible Ternary Metal Engine benchmark set (27B pp512/pp2048/
pp4096, pos2048 Base, pos2048 Adaptive MTP, optional 1.7B->8B SpecDec-k2),
prints a single Markdown table row to stdout, and writes raw JSON to
${TMPDIR:-/tmp}/ternary_bench_result.json.

Environment overrides:
  BENCH_MY_MAC_TIMEOUT  per-run timeout in seconds (default: 900)
  BENCH_MY_MAC_JSON     JSON result path (default: ${TMPDIR:-/tmp}/ternary_bench_result.json)
EOF
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  '') ;;
  *) printf '%s\n' "[bench_my_mac] ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
esac

MODEL_27B="models/bonsai-2.5-27b.bq35"
MTP_27B="models/bonsai-2.5-27b-mtp.bm2"
MODEL_8B="models/ternary-bonsai-8b.loct"
MODEL_17B="models/ternary-bonsai-1.7b.loct"

BIN_BONSAI="./build/bonsai2_llm"
BIN_TERNARY="./build/ternary_llm"

RESULT_JSON="${BENCH_MY_MAC_JSON:-${TMPDIR:-/tmp}/ternary_bench_result.json}"
TIMEOUT_SEC="${BENCH_MY_MAC_TIMEOUT:-900}"
case "$TIMEOUT_SEC" in
  ''|*[!0-9]*|0) TIMEOUT_SEC=900 ;;
esac

TMP="$(mktemp -d "${TMPDIR:-/tmp}/bench_my_mac.XXXXXX")" || {
  printf '%s\n' "[bench_my_mac] ERROR: mktemp failed" >&2
  exit 1
}
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

RUNS_PARTS="$TMP/runs.json.parts"
: > "$RUNS_PARTS"
RUN_COUNT=0
MAX_RSS_BYTES=0
NOTES=""
BUILD_PERFORMED=0
BUILD_OK_JSON="null"

ROW_PP512=""
ROW_PP2048=""
ROW_PP4096=""
ROW_POS_BASE_GPU=""
ROW_POS_BASE_WALL=""
ROW_POS_MTP_GPU=""
ROW_POS_MTP_WALL=""
ROW_SPEC_GPU=""
ROW_SPEC_WALL=""

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

trim() {
  printf '%s' "$1" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//'
}

json_escape() {
  tr '\t' ' ' | tr -d '\r' | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' | \
    awk 'BEGIN { ORS="" } { if (NR > 1) printf "\\n"; printf "%s", $0 }'
}

json_str_val() {
  printf '"%s"' "$(printf '%s' "$1" | json_escape)"
}

jn() {
  if [ -n "$1" ]; then printf '%s' "$1"; else printf 'null'; fi
}

fmt1() {
  if [ -z "$1" ]; then
    printf 'N/A'
  else
    awk -v x="$1" 'BEGIN { printf "%.1f", x }'
  fi
}

fmt_gb_bytes() {
  if [ -z "$1" ]; then
    printf 'N/A'
  else
    awk -v b="$1" 'BEGIN { printf "%.2f", b / 1073741824 }'
  fi
}

pair_fmt() {
  if [ -z "$1" ] || [ -z "$2" ]; then
    printf 'N/A'
  else
    awk -v g="$1" -v w="$2" 'BEGIN { printf "%.1f / %.1f", g, w }'
  fi
}

add_note() {
  local msg="$1"
  case "; $NOTES;" in
    *"; $msg;"*) ;;
    *)
      if [ -n "$NOTES" ]; then
        NOTES="$NOTES; $msg"
      else
        NOTES="$msg"
      fi
      ;;
  esac
}

make_prompt_ids() {
  # Exact Stage 10 daemon prompt_csv() formula:
  # ids[i] = ((i * 1103515245 + 12345) % 50000) + 100
  awk -v n="$1" 'BEGIN {
    for (i = 0; i < n; i++) {
      v = ((i * 1103515245 + 12345) % 50000) + 100
      printf "%s%d", (i ? "," : ""), v
    }
    printf "\n"
  }'
}

# ---------------------------------------------------------------------------
# Host / repo detection (all CPU-only standard macOS tools)
# ---------------------------------------------------------------------------

CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
CHIP="$(trim "$CHIP")"
if [ -z "$CHIP" ] || [ "$CHIP" = "Apple Processor" ]; then
  CHIP="$(system_profiler SPHardwareDataType 2>/dev/null | awk -F: '
    /^[ \t]*Chip:/ { v = $2; sub(/^[ \t]+/, "", v); sub(/[ \t]+$/, "", v); print v; exit }
  ')"
fi
[ -n "$CHIP" ] || CHIP="unknown"

MODEL_ID="$(sysctl -n hw.model 2>/dev/null || true)"
MODEL_ID="$(trim "$MODEL_ID")"
if [ -z "$MODEL_ID" ]; then
  MODEL_ID="$(system_profiler SPHardwareDataType 2>/dev/null | awk -F: '
    /^[ \t]*Model Identifier:/ { v = $2; sub(/^[ \t]+/, "", v); sub(/[ \t]+$/, "", v); print v; exit }
  ')"
fi
[ -n "$MODEL_ID" ] || MODEL_ID="unknown"

GPU_CORES="$(system_profiler SPDisplaysDataType 2>/dev/null | awk -F: '
  /Total Number of Cores:/ {
    v = $2; gsub(/[^0-9]/, "", v);
    if (v != "") { print v; exit }
  }
')"
case "$GPU_CORES" in
  ''|*[!0-9]*) GPU_CORES="" ;;
esac

MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || true)"
MEM_BYTES="$(printf '%s' "$MEM_BYTES" | tr -cd '0-9')"
if [ -z "$MEM_BYTES" ]; then
  MEM_GB_SP="$(system_profiler SPHardwareDataType 2>/dev/null | awk -F: '
    /^[ \t]*Memory:/ { v = $2; gsub(/[^0-9.]/, "", v); if (v != "") { print v; exit } }
  ')"
  case "$MEM_GB_SP" in
    ''|*[!0-9.]*) ;;
    *) MEM_BYTES="$(awk -v g="$MEM_GB_SP" 'BEGIN { printf "%.0f", g * 1073741824 }')" ;;
  esac
fi
case "$MEM_BYTES" in
  ''|*[!0-9]*) MEM_BYTES="" ;;
esac

MEM_GB=""
MEM_DISPLAY="N/A"
if [ -n "$MEM_BYTES" ] && [ "$MEM_BYTES" -gt 0 ] 2>/dev/null; then
  MEM_GB="$(awk -v b="$MEM_BYTES" 'BEGIN { printf "%.1f", b / 1073741824 }')"
  MEM_DISPLAY="$(awk -v g="$MEM_GB" 'BEGIN {
    if (g == int(g)) printf "%d GB", g; else printf "%.1f GB", g
  }')"
else
  MEM_BYTES=""
fi

MACOS_VER="$(sw_vers -productVersion 2>/dev/null || true)"
MACOS_VER="$(trim "$MACOS_VER")"
[ -n "$MACOS_VER" ] || MACOS_VER="N/A"
MACOS_BUILD="$(sw_vers -buildVersion 2>/dev/null || true)"
MACOS_BUILD="$(trim "$MACOS_BUILD")"
[ -n "$MACOS_BUILD" ] || MACOS_BUILD="unknown"
ARCH="$(uname -m 2>/dev/null || true)"
ARCH="$(trim "$ARCH")"
[ -n "$ARCH" ] || ARCH="unknown"
UNAME_S="$(uname -sr 2>/dev/null || true)"
UNAME_S="$(trim "$UNAME_S")"
[ -n "$UNAME_S" ] || UNAME_S="unknown"
TIMESTAMP="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

GIT_REV="$(git rev-parse --short HEAD 2>/dev/null || true)"
GIT_REV="$(trim "$GIT_REV")"
[ -n "$GIT_REV" ] || GIT_REV="unknown"
GIT_BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || true)"
GIT_BRANCH="$(trim "$GIT_BRANCH")"
[ -n "$GIT_BRANCH" ] || GIT_BRANCH="unknown"
GIT_DIRTY="false"
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
  GIT_DIRTY="true"
fi

printf '%s\n' "[bench_my_mac] host: chip=${CHIP} model=${MODEL_ID} gpu_cores=${GPU_CORES:-N/A} memory=${MEM_DISPLAY} macOS=${MACOS_VER} (${MACOS_BUILD}) arch=${ARCH}" >&2
printf '%s\n' "[bench_my_mac] repo: ${ROOT} (rev ${GIT_REV}, branch ${GIT_BRANCH}, dirty=${GIT_DIRTY})" >&2

# ---------------------------------------------------------------------------
# JSON run recording
# ---------------------------------------------------------------------------

# record_run <name> <status> <exit_code> <duration_sec> <timed_out 0/1>
#            <full_command> <command_display> <prompt_tokens> <max_new> <max_seq>
#            <prompt_tok> <ttft_ms> <decode_tok> <gpu_ms_per_tok> <gpu_tok_s>
#            <wall_ms_per_tok> <wall_tok_s> <prefill_tok_s> <peak_rss_bytes> <error_tail>
# Only the first 20 positional args are used; calls pass exactly 20 args.
# (Empty string => JSON null for numeric fields.)
record_run() {
  local name="$1" status="$2" exit_code="$3" duration_sec="$4" timed_out="$5"
  local full_command="$6" display="$7" prompt_n="$8" max_new="$9" max_seq="${10}"
  local prompt_tok="${11}" ttft_ms="${12}" decode_tok="${13}" gpu_ms="${14}"
  local gpu_tok_s="${15}" wall_ms="${16}" wall_tok_s="${17}" prefill="${18}"
  local peak_rss="${19}" error_tail="${20}"
  local timed_out_json="false"

  if [ "$status" != "ok" ]; then
    case "$status" in
      skipped_missing_required_models) add_note "missing required models (see stderr)" ;;
      skipped_build_failed) add_note "build failed (see stderr)" ;;
      skipped_missing_optional_models) add_note "specdec skipped (optional models missing)" ;;
      timeout) add_note "$name=timeout" ;;
      *) add_note "$name=$status" ;;
    esac
  fi

  case "$peak_rss" in
    ''|*[!0-9]*) ;;
    *)
      if [ "$peak_rss" -gt "$MAX_RSS_BYTES" ]; then
        MAX_RSS_BYTES="$peak_rss"
      fi
      ;;
  esac

  if [ "$timed_out" = "1" ]; then
    timed_out_json="true"
  fi

  {
    if [ "$RUN_COUNT" -gt 0 ]; then
      printf ',\n'
    fi
    printf '    {\n'
    printf '      "name": %s,\n' "$(json_str_val "$name")"
    printf '      "status": %s,\n' "$(json_str_val "$status")"
    printf '      "exit_code": %s,\n' "$(jn "$exit_code")"
    printf '      "duration_sec": %s,\n' "$(jn "$duration_sec")"
    printf '      "timed_out": %s,\n' "$timed_out_json"
    printf '      "command": %s,\n' "$(json_str_val "$full_command")"
    printf '      "command_display": %s,\n' "$(json_str_val "$display")"
    printf '      "prompt_tokens": %s,\n' "$(jn "$prompt_n")"
    printf '      "max_new": %s,\n' "$(jn "$max_new")"
    printf '      "max_seq": %s,\n' "$(jn "$max_seq")"
    printf '      "raw": {\n'
    printf '        "prompt_tok": %s,\n' "$(jn "$prompt_tok")"
    printf '        "ttft_ms": %s,\n' "$(jn "$ttft_ms")"
    printf '        "decode_tok": %s,\n' "$(jn "$decode_tok")"
    printf '        "gpu_ms_per_tok": %s,\n' "$(jn "$gpu_ms")"
    printf '        "gpu_tok_s": %s,\n' "$(jn "$gpu_tok_s")"
    printf '        "wall_ms_per_tok": %s,\n' "$(jn "$wall_ms")"
    printf '        "wall_tok_s": %s,\n' "$(jn "$wall_tok_s")"
    printf '        "peak_rss_bytes": %s\n' "$(jn "$peak_rss")"
    printf '      },\n'
    printf '      "derived": {\n'
    printf '        "prefill_tok_s": %s\n' "$(jn "$prefill")"
    printf '      },\n'
    printf '      "error_tail": %s\n' "$(json_str_val "$error_tail")"
    printf '    }'
  } >> "$RUNS_PARTS"
  RUN_COUNT=$((RUN_COUNT + 1))
}

# record_skipped <name> <status> <command_display> <prompt_tokens> <max_new> <max_seq>
record_skipped() {
  record_run "$1" "$2" "" "" "0" "$3" "$3" "$4" "$5" "$6" \
    "" "" "" "" "" "" "" "" "" ""
}

# ---------------------------------------------------------------------------
# Execution + timing parsing
# ---------------------------------------------------------------------------

# run_cmd <timeout_s> <stdout_log> <stderr_log> <program> [args...]
# Sets globals: R_EXIT, R_DUR, R_TIMED_OUT
run_cmd() {
  local timeout_s="$1" out_log="$2" err_log="$3"
  shift 3
  local t0 t1 now pid rc timed_out
  t0="$(date +%s)"
  /usr/bin/time -l "$@" >"$out_log" 2>"$err_log" &
  pid=$!
  timed_out=0
  while kill -0 "$pid" 2>/dev/null; do
    now="$(date +%s)"
    if [ $((now - t0)) -ge "$timeout_s" ]; then
      timed_out=1
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
      sleep 1
      pkill -KILL -P "$pid" 2>/dev/null || true
      kill -KILL "$pid" 2>/dev/null || true
      sleep 1
      break
    fi
    sleep 1
  done
  wait "$pid" 2>/dev/null
  rc=$?
  t1="$(date +%s)"
  R_DUR=$((t1 - t0))
  R_EXIT="$rc"
  R_TIMED_OUT="$timed_out"
}

# run_suite <name> <prompt_n> <max_new> <max_seq> <display> <program> [args...]
run_suite() {
  local name="$1" prompt_n="$2" max_new="$3" max_seq="$4" display="$5"
  shift 5

  local out_log="$TMP/${name}.out"
  local err_log="$TMP/${name}.err"
  local full_cmd="" a sep=""
  for a in "$@"; do
    full_cmd="${full_cmd}${sep}${a}"
    sep=" "
  done

  printf '%s\n' "[bench_my_mac] running ${name}: ${display}" >&2
  run_cmd "$TIMEOUT_SEC" "$out_log" "$err_log" "$@"

  local exit_code="$R_EXIT" duration_sec="$R_DUR" timed_out="$R_TIMED_OUT"
  local status="failed"
  local prompt_tok="" ttft_ms="" decode_tok="" gpu_ms="" gpu_tok_s=""
  local wall_ms="" wall_tok_s="" prefill="" rss="" fields="" line="" error_tail=""

  # Peak RSS from /usr/bin/time -l (bytes on macOS).
  rss="$(awk '/maximum resident set size/ { v = $1 } END { if (v != "") print v }' "$err_log" 2>/dev/null)"
  case "$rss" in
    ''|*[!0-9]*) rss="" ;;
  esac

  # Last timing line:
  # TTFT (%zu prompt tok): %.2f ms | Decode (%d tok): %.2f ms/tok GPU (%.1f tok/s) | %.2f ms/tok wall (%.1f tok/s)
  line="$(grep 'TTFT (' "$err_log" 2>/dev/null | grep 'Decode (' | tail -n 1)"
  if [ -n "$line" ]; then
    fields="$(printf '%s\n' "$line" | sed -E 's/[^0-9.]+/ /g')"
    set -- $fields
    if [ "$#" -ge 7 ]; then
      prompt_tok="$1"
      ttft_ms="$2"
      decode_tok="$3"
      gpu_ms="$4"
      gpu_tok_s="$5"
      wall_ms="$6"
      wall_tok_s="$7"
      case "$prompt_tok" in ''|*[!0-9]*) prompt_tok="" ;; esac
      case "$ttft_ms" in ''|*[!0-9.]*) ttft_ms="" ;; esac
      case "$decode_tok" in ''|*[!0-9]*) decode_tok="" ;; esac
      case "$gpu_ms" in ''|*[!0-9.]*) gpu_ms="" ;; esac
      case "$gpu_tok_s" in ''|*[!0-9.]*) gpu_tok_s="" ;; esac
      case "$wall_ms" in ''|*[!0-9.]*) wall_ms="" ;; esac
      case "$wall_tok_s" in ''|*[!0-9.]*) wall_tok_s="" ;; esac
      if [ -n "$prompt_tok" ] && [ -n "$ttft_ms" ]; then
        prefill="$(awk -v p="$prompt_tok" -v t="$ttft_ms" 'BEGIN {
          if (t + 0 > 0) printf "%.2f", (p + 0) * 1000.0 / (t + 0)
        }')"
      fi
      if [ -z "$prefill" ] || [ -z "$gpu_tok_s" ] || [ -z "$wall_tok_s" ]; then
        # Keep raw values if any, but the run is not usable for the table.
        prefill=""
      fi
    fi
  fi

  if [ "$timed_out" = "1" ]; then
    status="timeout"
  elif [ "$exit_code" = "0" ] && [ -n "$prefill" ]; then
    status="ok"
  else
    status="failed"
  fi

  if [ "$status" != "ok" ]; then
    error_tail="$(tail -n 8 "$err_log" 2>/dev/null | tr '\n' ' ' | tr -d '\r' | cut -c1-400)"
  fi

  if [ "$status" = "ok" ]; then
    case "$name" in
      pp512) ROW_PP512="$prefill" ;;
      pp2048) ROW_PP2048="$prefill" ;;
      pp4096) ROW_PP4096="$prefill" ;;
      pos2048_base)
        ROW_POS_BASE_GPU="$gpu_tok_s"
        ROW_POS_BASE_WALL="$wall_tok_s"
        ;;
      pos2048_mtp)
        ROW_POS_MTP_GPU="$gpu_tok_s"
        ROW_POS_MTP_WALL="$wall_tok_s"
        ;;
      specdec_8b_k2)
        ROW_SPEC_GPU="$gpu_tok_s"
        ROW_SPEC_WALL="$wall_tok_s"
        ;;
    esac
  fi

  printf '%s\n' "[bench_my_mac] ${name}: ${status} | prefill=$(fmt1 "$prefill") tok/s | GPU=$(fmt1 "$gpu_tok_s") tok/s | Wall=$(fmt1 "$wall_tok_s") tok/s | peak RSS=$(fmt_gb_bytes "$rss") GB | ${duration_sec}s" >&2

  record_run "$name" "$status" "$exit_code" "$duration_sec" "$timed_out" \
    "$full_cmd" "$display" "$prompt_n" "$max_new" "$max_seq" \
    "$prompt_tok" "$ttft_ms" "$decode_tok" "$gpu_ms" "$gpu_tok_s" \
    "$wall_ms" "$wall_tok_s" "$prefill" "$rss" "$error_tail"
}

# ---------------------------------------------------------------------------
# Output: Markdown row + JSON
# ---------------------------------------------------------------------------

build_row() {
  local chip_row gpu_row pp512 pp2048 pp4096 base_pair mtp_pair spec_pair
  local rss_row notes_row peak_gb

  chip_row="$(printf '%s' "$CHIP" | tr '|\n' '/ ')"
  [ -n "$chip_row" ] || chip_row="N/A"
  gpu_row="${GPU_CORES:-N/A}"
  pp512="$(fmt1 "$ROW_PP512")"
  pp2048="$(fmt1 "$ROW_PP2048")"
  pp4096="$(fmt1 "$ROW_PP4096")"
  base_pair="$(pair_fmt "$ROW_POS_BASE_GPU" "$ROW_POS_BASE_WALL")"
  mtp_pair="$(pair_fmt "$ROW_POS_MTP_GPU" "$ROW_POS_MTP_WALL")"
  spec_pair="$(pair_fmt "$ROW_SPEC_GPU" "$ROW_SPEC_WALL")"
  if [ "$MAX_RSS_BYTES" -gt 0 ] 2>/dev/null; then
    rss_row="$(awk -v b="$MAX_RSS_BYTES" 'BEGIN { printf "%.2f", b / 1073741824 }')"
    peak_gb="$rss_row"
  else
    rss_row="N/A"
    peak_gb=""
  fi
  notes_row="${NOTES:-all ok}"
  notes_row="$(printf '%s' "$notes_row" | tr '|' '/')"
  printf '| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' \
    "$chip_row" "$gpu_row" "$MEM_DISPLAY" "$MACOS_VER" \
    "$pp512" "$pp2048" "$pp4096" \
    "$base_pair" "$mtp_pair" "$spec_pair" \
    "$rss_row" "$notes_row"
}

write_json() {
  local out_dir peak_gb_json peak_bytes_json
  if [ "$MAX_RSS_BYTES" -gt 0 ] 2>/dev/null; then
    peak_gb_json="$(awk -v b="$MAX_RSS_BYTES" 'BEGIN { printf "%.4f", b / 1073741824 }')"
    peak_bytes_json="$MAX_RSS_BYTES"
  else
    peak_gb_json=""
    peak_bytes_json=""
  fi
  out_dir="$(dirname "$RESULT_JSON")"
  if [ ! -d "$out_dir" ]; then
    mkdir -p "$out_dir" 2>/dev/null || true
  fi

  {
    printf '{\n'
    printf '  "schema": "ternary_bench_my_mac_v1",\n'
    printf '  "timestamp": %s,\n' "$(json_str_val "$TIMESTAMP")"
    printf '  "host": {\n'
    printf '    "chip": %s,\n' "$(json_str_val "$CHIP")"
    printf '    "model_identifier": %s,\n' "$(json_str_val "$MODEL_ID")"
    printf '    "gpu_cores": %s,\n' "$(jn "$GPU_CORES")"
    printf '    "unified_memory_bytes": %s,\n' "$(jn "$MEM_BYTES")"
    printf '    "unified_memory_gb": %s,\n' "$(jn "$MEM_GB")"
    printf '    "unified_memory_display": %s,\n' "$(json_str_val "$MEM_DISPLAY")"
    printf '    "macos_version": %s,\n' "$(json_str_val "$MACOS_VER")"
    printf '    "macos_build": %s,\n' "$(json_str_val "$MACOS_BUILD")"
    printf '    "arch": %s,\n' "$(json_str_val "$ARCH")"
    printf '    "uname": %s\n' "$(json_str_val "$UNAME_S")"
    printf '  },\n'
    printf '  "repo": {\n'
    printf '    "git_rev": %s,\n' "$(json_str_val "$GIT_REV")"
    printf '    "git_branch": %s,\n' "$(json_str_val "$GIT_BRANCH")"
    printf '    "git_dirty": %s,\n' "$GIT_DIRTY"
    printf '    "root": %s\n' "$(json_str_val "$ROOT")"
    printf '  },\n'
    printf '  "settings": {\n'
    printf '    "timeout_sec": %s,\n' "$TIMEOUT_SEC"
    printf '    "prompt_formula": "ids[i] = ((i * 1103515245 + 12345) %% 50000) + 100",\n'
    printf '    "build_command": "cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4",\n'
    printf '    "build_performed": %s,\n' "$([ "$BUILD_PERFORMED" = "1" ] && printf true || printf false)"
    printf '    "build_ok": %s,\n' "$BUILD_OK_JSON"
    printf '    "units": "tok/s; memory and peak RSS in GB = GiB (2^30 bytes)"\n'
    printf '  },\n'
    printf '  "table_columns": [\n'
    printf '    "Chip",\n'
    printf '    "GPU Cores",\n'
    printf '    "Unified Memory",\n'
    printf '    "macOS",\n'
    printf '    "pp512 (tok/s)",\n'
    printf '    "pp2048 (tok/s)",\n'
    printf '    "pp4096 (tok/s)",\n'
    printf '    "pos2048 Base GPU/Wall (tok/s)",\n'
    printf '    "pos2048 Adaptive MTP GPU/Wall (tok/s)",\n'
    printf '    "1.7B->8B SpecDec-k2 GPU/Wall (tok/s)",\n'
    printf '    "Peak RSS (GB)",\n'
    printf '    "Notes"\n'
    printf '  ],\n'
    printf '  "runs": [\n'
    if [ -s "$RUNS_PARTS" ]; then
      cat "$RUNS_PARTS"
      printf '\n'
    fi
    printf '  ],\n'
    printf '  "summary": {\n'
    printf '    "peak_rss_bytes": %s,\n' "$(jn "$peak_bytes_json")"
    printf '    "peak_rss_gb": %s,\n' "$(jn "$peak_gb_json")"
    printf '    "notes": %s,\n' "$(json_str_val "${NOTES:-all ok}")"
    printf '    "row": %s\n' "$(json_str_val "$FINAL_ROW")"
    printf '  }\n'
    printf '}\n'
  } > "$RESULT_JSON"

  printf '%s\n' "[bench_my_mac] wrote JSON: ${RESULT_JSON}" >&2
}

finalize() {
  FINAL_ROW="$(build_row)"
  write_json
  # Single stdout line: copy-pasteable Markdown table row.
  printf '%s\n' "$FINAL_ROW"
}

# ---------------------------------------------------------------------------
# Model checks
# ---------------------------------------------------------------------------

printf '%s\n' "| Chip | GPU Cores | Unified Memory | macOS | pp512 (tok/s) | pp2048 (tok/s) | pp4096 (tok/s) | pos2048 Base GPU/Wall (tok/s) | pos2048 Adaptive MTP GPU/Wall (tok/s) | 1.7B->8B SpecDec-k2 GPU/Wall (tok/s) | Peak RSS (GB) | Notes |" >&2
printf '%s\n' "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |" >&2

require_missing=0
[ -f "$MODEL_27B" ] || require_missing=1
[ -f "$MTP_27B" ] || require_missing=1

if [ "$require_missing" -eq 1 ]; then
  {
    printf '%s\n' "[bench_my_mac] ERROR: required model file(s) are missing:"
    [ -f "$MODEL_27B" ] || printf '  - %s\n' "$MODEL_27B"
    [ -f "$MTP_27B" ] || printf '  - %s\n' "$MTP_27B"
    cat <<'EOF'

Prepare the 27B + MTP v2 model files first (Python 3 + a Hugging Face snapshot of
prism-ml/Ternary-Bonsai-2.5-27B, see README.md "Quick Start"):
  python3 scripts/convert_bonsai2.py     --model-dir <hf-snapshot> --out models/bonsai-2.5-27b.bq35
  python3 scripts/convert_bonsai2_mtp.py --mtp-file <hf-snapshot>/mtp/mtp-v2-head.safetensors --out models/bonsai-2.5-27b-mtp.bm2

Optional 1.7B->8B specdec models (not required):
  python3 scripts/convert_bonsai.py --model-dir <hf-snapshot-8b>   --out models/ternary-bonsai-8b.loct
  python3 scripts/convert_bonsai.py --model-dir <hf-snapshot-1.7b> --out models/ternary-bonsai-1.7b.loct
EOF
  } >&2

  record_skipped pp512 skipped_missing_required_models \
    "./build/bonsai2_llm --model $MODEL_27B --prompt-ids <512 deterministic ids> --max-new 8 --max-seq 1024" 512 8 1024
  record_skipped pp2048 skipped_missing_required_models \
    "./build/bonsai2_llm --model $MODEL_27B --prompt-ids <2048 deterministic ids> --max-new 8 --max-seq 4096" 2048 8 4096
  record_skipped pp4096 skipped_missing_required_models \
    "./build/bonsai2_llm --model $MODEL_27B --prompt-ids <4096 deterministic ids> --max-new 8 --max-seq 6144" 4096 8 6144
  record_skipped pos2048_base skipped_missing_required_models \
    "./build/bonsai2_llm --model $MODEL_27B --prompt-ids <2048 deterministic ids> --max-new 32 --max-seq 6144" 2048 32 6144
  record_skipped pos2048_mtp skipped_missing_required_models \
    "./build/bonsai2_llm --model $MODEL_27B --mtp $MTP_27B --draft-k 0 --prompt-ids <2048 deterministic ids> --max-new 32 --max-seq 6144" 2048 32 6144
  record_skipped specdec_8b_k2 skipped_missing_required_models \
    "./build/ternary_llm --model $MODEL_8B --draft-model $MODEL_17B --spec-k 2 --max-new 64 --max-seq 1024" "" 64 1024
  finalize
  exit 1
fi

OPTIONAL_OK=0
if [ -f "$MODEL_8B" ] && [ -f "$MODEL_17B" ]; then
  OPTIONAL_OK=1
else
  printf '%s\n' "[bench_my_mac] NOTE: optional 1.7B->8B specdec model(s) missing; skipping specdec_8b_k2." >&2
  [ -f "$MODEL_8B" ] || printf '  missing: %s\n' "$MODEL_8B" >&2
  [ -f "$MODEL_17B" ] || printf '  missing: %s\n' "$MODEL_17B" >&2
  cat >&2 <<'EOF'
  prepare (optional, Python 3 + Hugging Face snapshots):
    python3 scripts/convert_bonsai.py --model-dir <hf-snapshot-8b>   --out models/ternary-bonsai-8b.loct
    python3 scripts/convert_bonsai.py --model-dir <hf-snapshot-1.7b> --out models/ternary-bonsai-1.7b.loct
EOF
fi

# ---------------------------------------------------------------------------
# Build Release if binaries are missing
# ---------------------------------------------------------------------------

NEED_BUILD=0
if [ ! -x "$BIN_BONSAI" ]; then
  NEED_BUILD=1
fi
if [ "$OPTIONAL_OK" -eq 1 ] && [ ! -x "$BIN_TERNARY" ]; then
  NEED_BUILD=1
fi

if [ "$NEED_BUILD" -eq 1 ]; then
  BUILD_PERFORMED=1
  printf '%s\n' "[bench_my_mac] binaries missing -> building Release: cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4" >&2
  BUILD_LOG="$TMP/build.log"
  if cmake -B build -DCMAKE_BUILD_TYPE=Release >"$BUILD_LOG" 2>&1 && \
     cmake --build build -j4 >>"$BUILD_LOG" 2>&1; then
    BUILD_OK_JSON="true"
    printf '%s\n' "[bench_my_mac] build complete." >&2
  else
    BUILD_OK_JSON="false"
    printf '%s\n' "[bench_my_mac] ERROR: build failed (last log lines):" >&2
    tail -n 40 "$BUILD_LOG" >&2
  fi
else
  BUILD_OK_JSON="true"
fi

if [ "$BUILD_OK_JSON" = "false" ] || \
   [ ! -x "$BIN_BONSAI" ] || \
   { [ "$OPTIONAL_OK" -eq 1 ] && [ ! -x "$BIN_TERNARY" ]; }; then
  [ "$BUILD_OK_JSON" = "false" ] || printf '%s\n' "[bench_my_mac] ERROR: expected binary missing after build." >&2
  record_skipped pp512 skipped_build_failed \
    "./build/bonsai2_llm --model $MODEL_27B --prompt-ids <512 deterministic ids> --max-new 8 --max-seq 1024" 512 8 1024
  record_skipped pp2048 skipped_build_failed \
    "./build/bonsai2_llm --model $MODEL_27B --prompt-ids <2048 deterministic ids> --max-new 8 --max-seq 4096" 2048 8 4096
  record_skipped pp4096 skipped_build_failed \
    "./build/bonsai2_llm --model $MODEL_27B --prompt-ids <4096 deterministic ids> --max-new 8 --max-seq 6144" 4096 8 6144
  record_skipped pos2048_base skipped_build_failed \
    "./build/bonsai2_llm --model $MODEL_27B --prompt-ids <2048 deterministic ids> --max-new 32 --max-seq 6144" 2048 32 6144
  record_skipped pos2048_mtp skipped_build_failed \
    "./build/bonsai2_llm --model $MODEL_27B --mtp $MTP_27B --draft-k 0 --prompt-ids <2048 deterministic ids> --max-new 32 --max-seq 6144" 2048 32 6144
  record_skipped specdec_8b_k2 skipped_build_failed \
    "./build/ternary_llm --model $MODEL_8B --draft-model $MODEL_17B --spec-k 2 --max-new 64 --max-seq 1024" "" 64 1024
  finalize
  exit 1
fi

# ---------------------------------------------------------------------------
# Benchmarks (sequential; mirrors Stage 10 daemon suites)
# ---------------------------------------------------------------------------

IDS512="$(make_prompt_ids 512)"
run_suite pp512 512 8 1024 \
  "./build/bonsai2_llm --model $MODEL_27B --prompt-ids <512 deterministic ids> --max-new 8 --max-seq 1024" \
  "$BIN_BONSAI" --model "$MODEL_27B" --prompt-ids "$IDS512" --max-new 8 --max-seq 1024
unset IDS512

IDS2048="$(make_prompt_ids 2048)"
run_suite pp2048 2048 8 4096 \
  "./build/bonsai2_llm --model $MODEL_27B --prompt-ids <2048 deterministic ids> --max-new 8 --max-seq 4096" \
  "$BIN_BONSAI" --model "$MODEL_27B" --prompt-ids "$IDS2048" --max-new 8 --max-seq 4096

IDS4096="$(make_prompt_ids 4096)"
run_suite pp4096 4096 8 6144 \
  "./build/bonsai2_llm --model $MODEL_27B --prompt-ids <4096 deterministic ids> --max-new 8 --max-seq 6144" \
  "$BIN_BONSAI" --model "$MODEL_27B" --prompt-ids "$IDS4096" --max-new 8 --max-seq 6144
unset IDS4096

run_suite pos2048_base 2048 32 6144 \
  "./build/bonsai2_llm --model $MODEL_27B --prompt-ids <2048 deterministic ids> --max-new 32 --max-seq 6144" \
  "$BIN_BONSAI" --model "$MODEL_27B" --prompt-ids "$IDS2048" --max-new 32 --max-seq 6144

run_suite pos2048_mtp 2048 32 6144 \
  "./build/bonsai2_llm --model $MODEL_27B --mtp $MTP_27B --draft-k 0 --prompt-ids <2048 deterministic ids> --max-new 32 --max-seq 6144" \
  "$BIN_BONSAI" --model "$MODEL_27B" --mtp "$MTP_27B" --draft-k 0 --prompt-ids "$IDS2048" --max-new 32 --max-seq 6144
unset IDS2048

if [ "$OPTIONAL_OK" -eq 1 ]; then
  run_suite specdec_8b_k2 "" 64 1024 \
    "./build/ternary_llm --model $MODEL_8B --draft-model $MODEL_17B --spec-k 2 --max-new 64 --max-seq 1024" \
    "$BIN_TERNARY" --model "$MODEL_8B" --draft-model "$MODEL_17B" --spec-k 2 --max-new 64 --max-seq 1024
else
  record_skipped specdec_8b_k2 skipped_missing_optional_models \
    "./build/ternary_llm --model $MODEL_8B --draft-model $MODEL_17B --spec-k 2 --max-new 64 --max-seq 1024" "" 64 1024
fi

finalize

# Exit 0 if every required run succeeded; optional specdec skip does not fail.
# If specdec was available but failed/timed out, exit non-zero as well.
REQUIRED_OK=1
for name in pp512 pp2048 pp4096 pos2048_base pos2048_mtp; do
  case "$NOTES" in
    *"$name="*) REQUIRED_OK=0 ;;
  esac
done
if [ "$OPTIONAL_OK" -eq 1 ]; then
  case "$NOTES" in
    *"specdec_8b_k2="*) REQUIRED_OK=0 ;;
  esac
fi

if [ "$REQUIRED_OK" -eq 1 ]; then
  exit 0
else
  exit 1
fi
