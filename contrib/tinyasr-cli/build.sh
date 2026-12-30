#!/bin/bash
# Build TinyASR (C API) and the tinyasr-cli wrapper used by local-studio-mcp's transcribe_media tool.
#
# usage: contrib/tinyasr-cli/build.sh /path/to/tinyasr-checkout
#   -> /path/to/tinyasr-checkout/cli/tinyasr-cli
# Needs cargo (Rust), a C compiler (cc) and, at run time, ffmpeg on PATH.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TINYASR="$(cd "${1:?usage: build.sh /path/to/tinyasr}" && pwd)"
[ -f "$TINYASR/include/tinyasr.h" ] || { echo "not a tinyasr checkout: $TINYASR" >&2; exit 1; }

# TinyASR uses AVX-512 intrinsics that are stable from Rust 1.89. Older toolchains (tested: 1.85.1) need the
# feature gates, enabled here without editing TinyASR's source.
RUSTFLAGS_EXTRA=""
if ! rustc --version | awk '{split($2,v,"."); exit !(v[1]>1 || v[2]>=89)}'; then
  export RUSTC_BOOTSTRAP=1
  RUSTFLAGS_EXTRA="-Zcrate-attr=feature(stdarch_x86_avx512) -Zcrate-attr=feature(avx512_target_feature) -Zcrate-attr=feature(target_feature_11)"
fi
(cd "$TINYASR" && RUSTFLAGS="${RUSTFLAGS:-} $RUSTFLAGS_EXTRA" cargo build --release --features c-api)

mkdir -p "$TINYASR/cli"
cc -O2 -Wall -Wextra -Wno-format-truncation -std=c11 -I "$TINYASR/include" "$HERE/tinyasr_cli.c" \
  "$TINYASR/target/release/libtinyasr.a" -lpthread -ldl -lm -o "$TINYASR/cli/tinyasr-cli"
echo "built $TINYASR/cli/tinyasr-cli"
