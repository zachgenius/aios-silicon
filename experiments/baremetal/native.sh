#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
pkg=$(realpath "${1:?typed package}")
mkdir -p "${2:?output}"
cd "$2"
flags=(-std=c++20 -O3 -ffreestanding -fno-builtin -fno-math-errno -ffp-contract=off
       -mno-red-zone -fno-strict-aliasing -fpic -fshort-wchar -fno-rtti
       -fno-stack-protector -fno-exceptions -fno-asynchronous-unwind-tables
       -I"$src/../freestanding" -I"$pkg" -march=x86-64)
hostflags=()
if [[ ${CONTEXT_BENCH:-0} == 1 ]]; then flags+=(-DAIOS_CONTEXT_BENCH); fi
case "${4:-scalar}" in
    scalar) ;;
    avx512|avx512-asm|avx512-rows|avx512-prefill|avx512-prefill-asm)
        [[ $3 == avx512f ]] || exit 2
        if [[ $4 == avx512-prefill* ]]; then
            grep -q '^#define AIOS_SHARED_PREFILL 1' "$pkg/program.inc" || {
                echo 'prefill profile requires a fresh shared graph compilation' >&2
                exit 2
            }
            flags+=(-DAIOS_PREFILL -DAIOS_TRIM -DAIOS_ROTARY -DAIOS_PANELS)
            if [[ $4 == avx512-prefill-asm ]]; then flags+=(-DAIOS_PROJECT_ASM); fi
        fi
        if [[ $4 == avx512-rows || $4 == avx512-prefill* ]]; then flags+=(-DAIOS_ROW_NORM); fi
        if [[ $4 == avx512-asm ]]; then flags+=(-DAIOS_PEAK=2); else flags+=(-DAIOS_PEAK=1); fi ;;
    *) exit 2 ;;
esac
if grep -q '^#ifndef AIOS_LONG_REQUEST' "$pkg/program.inc"; then
    flags+=(-DAIOS_LONG_REQUEST)
    hostflags+=(-DAIOS_LONG_REQUEST)
fi
if grep -q '^#ifndef AIOS_XL_REQUEST' "$pkg/program.inc"; then
    flags+=(-DAIOS_XL_REQUEST)
    hostflags+=(-DAIOS_XL_REQUEST)
fi
if [[ ${AIOS_DIRECT:-0} == 1 ]]; then
    flags+=(-DAIOS_CANCEL)
    hostflags+=(-DAIOS_CANCEL)
fi
if python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("parallel_rows") else 1)' "$pkg/guest.json"; then
    flags+=(-DAIOS_TEAM)
    hostflags+=(-DAIOS_TEAM -pthread)
fi
case "$3" in
  sse2) ;;
  avx2|avx512f) flags+=(-mavx2 -mfma -mf16c -DAIOS_AVX2)
      if [[ $3 == avx512f ]]; then flags+=(-DAIOS_ZMM); hostflags+=(-DAIOS_ZMM); fi ;;
  *) exit 2 ;;
esac
if grep -q '^#define AIOS_DRAFT_SCREEN 1' "$pkg/program.inc"; then
    case "${AIOS_DRAFT_BUCKETS:-1024}" in
        1024|4096|16384) flags+=("-DAIOS_DRAFT_BUCKETS=${AIOS_DRAFT_BUCKETS:-1024}") ;;
        *) echo 'unsupported draft shortlist'; exit 1 ;;
    esac
    hostflags+=(-DAIOS_DRAFT_SCREEN)
fi
if grep -q '^#define AIOS_VERIFY4 1' "$pkg/program.inc"; then
    hostflags+=(-DAIOS_VERIFY4)
fi
if grep -q 'constexpr size_t batchStride=' "$pkg/layout.h"; then
    hostflags+=(-DAIOS_BATCH4)
fi
if [[ $3 != avx2 ]] && grep -q '"decode_probe": true' "$pkg/guest.json"; then
    echo 'decode probe requires AVX2'
    exit 1
fi
g++ "${flags[@]}" -c "$src/../freestanding/guest.cpp" -o engine.o
nm -u engine.o
g++ -std=c++20 -O2 "${hostflags[@]}" -I"$src/../freestanding" -I"$pkg" "$src/host.cpp" engine.o -o host
