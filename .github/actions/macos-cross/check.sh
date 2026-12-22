#!/usr/bin/env bash
# Check what a Linux runner compiled for macOS (ADR 0023): the binaries run on
# the oldest macOS the release supports and load only libraries every Mac has,
# and aws-lc kept its assembly, its second entropy source and the protections
# that Apple's compiler turns on and Zig's leaves out.
#
# usage: check.sh <target/aarch64-apple-darwin/profile> <binary>...
set -euo pipefail

profile_dir=$1
shift
[ "$#" -gt 0 ] || { echo "::error::no binaries to check"; exit 2; }
want=${MACOSX_DEPLOYMENT_TARGET:?}
llvm=$(dirname "$(rustc +1.95.0 --print target-libdir)")/bin
failed=0

problem() {
  echo "::error::$1"
  failed=1
}

# Prints each file's minos on a line, joined with commas when it has several.
oldest_macos() {
  "$llvm/llvm-objdump" --macho --private-headers "$@" | awk '
    /^[^ \t].*:$/ { if (seen) print minos; seen = 1; minos = "" }
    $1 == "cmd" { build = $2 == "LC_BUILD_VERSION" }
    build && $1 == "minos" { minos = minos (minos == "" ? "" : ",") $2 }
    END { if (seen) print minos }
  '
}

for name in "$@"; do
  binary="$profile_dir/$name"
  minos=$(oldest_macos "$binary")
  [ "$minos" = "$want" ] || problem "$name targets macOS '$minos', not $want"
  libraries=$("$llvm/llvm-objdump" --macho --dylibs-used "$binary" | awk 'NR > 1 { print $1 }')
  grep -qxF /usr/lib/libSystem.B.dylib <<< "$libraries" || problem "$name does not load libSystem"
  extra=$(grep -vxE '/usr/lib/(libSystem\.B|libiconv\.2)\.dylib' <<< "$libraries" || true)
  [ -z "$extra" ] || problem "$name loads $extra"
  echo "$name: macOS $minos, loads" $libraries
done

found=$(find "$profile_dir/build" -path '*/aws-lc-sys-*/out/*.o')
if [ -z "$found" ]; then
  problem "no aws-lc objects under $profile_dir/build"
  exit 1
fi
mapfile -t objects <<< "$found"
targets=$(oldest_macos "${objects[@]}")
on_target=$(grep -cxF "$want" <<< "$targets" || true)
[ "$on_target" -eq "${#objects[@]}" ] ||
  problem "$on_target of ${#objects[@]} aws-lc objects target macOS $want"

# Sets $object, or reports the name and fails.
find_object() {
  object=$(printf '%s\n' "${objects[@]}" | grep -E "/[0-9a-f]+-$1\.o$" || true)
  [ -f "$object" ] || { problem "want one aws-lc object named $1, found '$object'"; return 1; }
}

calls() {
  "$llvm/llvm-nm" --undefined-only --just-symbol-name "$object" | grep -xF "$1" > /dev/null ||
    problem "aws-lc $(basename "$object") never calls $1"
}

for name in aesv8-armx aesv8-gcm-armv8 armv8-mont bignum_montmul_p384 chacha-armv8 \
  ghashv8-armx p256-armv8-asm sha256-armv8 sha512-armv8; do
  if find_object "$name"; then
    text=$("$llvm/llvm-size" -m "$object" | awk '$1 == "Section" && /__text/ { sum += $NF } END { print sum + 0 }')
    [ "$text" -gt 0 ] || problem "aws-lc $name holds no code"
  fi
done

if find_object jitterentropy-noise; then
  calls _clock_gettime_nsec_np
fi

# bcm holds most of aws-lc's C code, and the frames that are large enough to probe.
if find_object bcm; then
  calls ___assert_rtn
  calls ___stack_chk_fail
  "$llvm/llvm-objdump" --disassemble --no-show-raw-insn "$object" |
    awk '/sub\tsp, sp, #0x1, lsl #12/ { page = NR } /str\txzr, \[sp\]/ && page && page == NR - 1 { found = 1 } END { exit !found }' ||
    problem "aws-lc bcm never probes the stack"
fi

echo "aws-lc: ${#objects[@]} objects"
exit "$failed"
