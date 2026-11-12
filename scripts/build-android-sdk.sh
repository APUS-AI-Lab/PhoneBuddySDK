#!/usr/bin/env bash
# Build the Android shared libraries (JNI-loadable .so), output per ABI.
#
# Outputs to dist/android/jniLibs/<abi>/libphone_buddy_ffi.so
#
# Requires: Android NDK (default lookup in $ANDROID_NDK_HOME,
# $ANDROID_HOME/ndk/*, ~/Library/Android/sdk/ndk/*).
#
# Usage: ./scripts/build-android-sdk.sh [abi... | --all]   # default: arm64-v8a
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# ── Locate cargo/rustup ─────────────────────────────────────────────────
if ! command -v cargo >/dev/null 2>&1; then
  if [[ -f "$HOME/.cargo/env" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
  fi
  export PATH="$HOME/.cargo/bin:$PATH"
fi
command -v cargo >/dev/null 2>&1 || { echo "cargo not found; please install Rust first" >&2; exit 1; }

# Fall back cleanly when sccache (configured in .cargo/config.toml) is not installed.
if ! command -v sccache >/dev/null 2>&1 && [[ -z "${RUSTC_WRAPPER+x}" ]]; then
  export RUSTC_WRAPPER=""
fi

# ── Locate NDK ──────────────────────────────────────────────────────────
NDK="${ANDROID_NDK_HOME:-}"
if [[ -z "$NDK" ]]; then
  for cand in \
    "${ANDROID_HOME:-$HOME/Library/Android/sdk}/ndk"/* \
    "$HOME/Library/Android/sdk/ndk"/*; do
    if [[ -d "$cand" ]]; then NDK="$cand"; break; fi
  done
fi
if [[ -z "$NDK" || ! -d "$NDK" ]]; then
  echo "Android NDK not found; please set ANDROID_NDK_HOME" >&2
  exit 1
fi
PREBUILT_ROOT="$NDK/toolchains/llvm/prebuilt"
HOST_TAG=""
case "$(uname -s)" in
  Darwin)
    for tag in darwin-arm64 darwin-aarch64 darwin-x86_64; do
      if [[ -d "$PREBUILT_ROOT/$tag/bin" ]]; then
        HOST_TAG="$tag"
        break
      fi
    done
    ;;
  Linux)
    case "$(uname -m)" in
      aarch64|arm64)
        cand_tags=(linux-aarch64 linux-arm64 linux-x86_64)
        ;;
      *)
        cand_tags=(linux-x86_64 linux-aarch64 linux-arm64)
        ;;
    esac
    for tag in "${cand_tags[@]}"; do
      if [[ -d "$PREBUILT_ROOT/$tag/bin" ]]; then
        HOST_TAG="$tag"
        break
      fi
    done
    ;;
esac
if [[ -z "$HOST_TAG" ]]; then
  for d in "$PREBUILT_ROOT"/*/bin; do
    if [[ -d "$d" ]]; then
      HOST_TAG="$(basename "$(dirname "$d")")"
      break
    fi
  done
fi
NDK_BIN="$PREBUILT_ROOT/$HOST_TAG/bin"
if [[ -z "$HOST_TAG" || ! -d "$NDK_BIN" ]]; then
  echo "NDK toolchain directory does not exist under: $PREBUILT_ROOT" >&2
  exit 1
fi
echo "==> Using NDK: $NDK ($HOST_TAG)"

declare -a ABIS
if [[ $# -gt 0 ]]; then
  if [[ "$1" == "--all" ]]; then
    ABIS=(arm64-v8a x86_64 armeabi-v7a x86)
  else
    ABIS=("$@")
  fi
else
  # Default to arm64-v8a (modern physical Android devices)
  ABIS=(arm64-v8a)
fi

OUT="$ROOT/dist/android/jniLibs"
mkdir -p "$OUT"

echo "==> Generating C header"
PB_BUILD_HEADER=1 cargo build -p phone-buddy-ffi --quiet
mkdir -p "$ROOT/dist/android/include"
cp crates/phone-buddy-ffi/include/phone_buddy.h "$ROOT/dist/android/include/"

triple_for() {
  case "$1" in
    arm64-v8a) echo "aarch64-linux-android" ;;
    x86_64) echo "x86_64-linux-android" ;;
    armeabi-v7a) echo "armv7-linux-androideabi" ;;
    x86) echo "i686-linux-android" ;;
    *) echo "" ;;
  esac
}
cc_for() {
  case "$1" in
    aarch64-linux-android) echo "aarch64-linux-android24-clang" ;;
    x86_64-linux-android) echo "x86_64-linux-android24-clang" ;;
    armv7-linux-androideabi) echo "armv7a-linux-androideabi24-clang" ;;
    i686-linux-android) echo "i686-linux-android24-clang" ;;
    *) echo "" ;;
  esac
}

for abi in "${ABIS[@]}"; do
  triple="$(triple_for "$abi")"
  if [[ -z "$triple" ]]; then echo "Unknown ABI: $abi" >&2; exit 2; fi
  cc="$NDK_BIN/$(cc_for "$triple")"
  envname="$(echo "$triple" | tr '-' '_')"
  envupper="$(echo "$envname" | tr '[:lower:]' '[:upper:]')"
  rustflags_var="CARGO_TARGET_${envupper}_RUSTFLAGS"
  target_rustflags="$(printenv "$rustflags_var" 2>/dev/null || true)"
  case "$triple" in
    aarch64-linux-android|x86_64-linux-android)
      if [[ "$target_rustflags" != *"max-page-size=16384"* ]]; then
        target_rustflags="${target_rustflags:+$target_rustflags }-C link-arg=-Wl,-z,max-page-size=16384"
      fi
      ;;
  esac

  echo "==> Building $abi ($triple)"
  env "CC_${envname}=$cc" \
      "AR_${envname}=$NDK_BIN/llvm-ar" \
      "CARGO_TARGET_${envupper}_LINKER=$cc" \
      "${rustflags_var}=$target_rustflags" \
      "PATH=$NDK_BIN:$PATH" \
    cargo build -p phone-buddy-ffi --target "$triple" --release

  mkdir -p "$OUT/$abi"
  cp "target/$triple/release/libphone_buddy_ffi.so" "$OUT/$abi/"
  "$NDK_BIN/llvm-strip" "$OUT/$abi/libphone_buddy_ffi.so" 2>/dev/null || true
done

echo ""
echo "Done: $OUT"
find "$OUT" -name "*.so" -exec ls -lh {} \;
cat <<'HELP'

Android integration steps:
  1. Copy dist/android/jniLibs into app/src/main/jniLibs (or configure
     abiFilters).
  2. Copy examples/android/NativeAgent.kt (package org.phonebuddy) into your
     Android source tree. The JNI bridge (crates/phone-buddy-ffi/c_src/phonebuddy_jni.c)
     is already compiled directly into libphone_buddy_ffi.so.
HELP
