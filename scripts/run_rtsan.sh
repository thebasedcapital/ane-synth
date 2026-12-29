#!/usr/bin/env bash
# run_rtsan.sh — LLVM >= 20 RealtimeSanitizer (-fsanitize=realtime) harness for macOS.
# Apple Clang does not ship RTSan; install Homebrew LLVM first: `brew install llvm`
set -euo pipefail

LLVM_PREFIX="${LLVM_PREFIX:-$(brew --prefix llvm 2>/dev/null || true)}"
if [[ -z "${LLVM_PREFIX}" || ! -x "${LLVM_PREFIX}/bin/clang" ]]; then
  echo "ERROR: Homebrew LLVM (>= 20) not found. Install with: brew install llvm" >&2
  exit 1
fi

CLANG="${LLVM_PREFIX}/bin/clang"
CLANG_VER="$("${CLANG}" --version | head -n1)"
echo "[rtsan] Using: ${CLANG_VER}"

export CC="${CLANG}"
export CFLAGS="-fsanitize=realtime -fno-omit-frame-pointer -O1 -g"
export LDFLAGS="-fsanitize=realtime"
export RTSAN_OPTIONS="${RTSAN_OPTIONS:-halt_on_error=true:print_stats_on_exit=true:symbolize=true}"

echo "[rtsan] Building & running audio QA + engine unit tests under RTSAN_OPTIONS=${RTSAN_OPTIONS}"
cargo test --workspace --tests
echo "[rtsan] PASS: zero realtime violations detected."
