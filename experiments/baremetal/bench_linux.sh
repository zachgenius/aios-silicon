#!/usr/bin/env bash
# E601. Create two independent Linux harnesses. No firmware or host changes.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
pkg=$(realpath "${1:?parallel x86 session directory}")
llama=$(realpath "${2:?llama.cpp source}")
build=$(realpath "${3:?llama.cpp static CPU build}")
mkdir "${4:?fresh output directory}"
cd "$4"
common=(-std=c++20 -O3 -pthread -I"$src/../freestanding" -I"$pkg")
if grep -q '^#ifndef AIOS_LONG_REQUEST' "$pkg/program.inc"; then
    common+=(-DAIOS_LONG_REQUEST)
fi
if grep -q '^#ifndef AIOS_XL_REQUEST' "$pkg/program.inc"; then
    common+=(-DAIOS_XL_REQUEST)
fi
if [[ ${CONTEXT_BENCH:-0} == 1 ]]; then
    capacity=$(python3 -BS -c 'import sys,json;print(int(json.load(open(sys.argv[1]))["capacity"]))' "$pkg/guest.json")
    common+=("-DAIOS_CONTEXT_BENCH=$capacity")
fi
if [[ ${FEEDBACK:-0} == 1 ]]; then common+=(-DAIOS_FEEDBACK_BENCH); fi
if [[ ${STATIC:-0} == 1 ]]; then common+=(-static); fi
g++ "${common[@]}" "$src/bench_q35.cpp" "$pkg/vm/engine.o" -o native
if [[ ${TEXT_PANEL:-0} == 1 ]]; then
    [[ ${CONTEXT_BENCH:-0} == 1 ]]
    common+=(-DAIOS_TEXT_PANEL)
fi
g++ "${common[@]}" -DPEER_LLAMA -I"$llama/include" -I"$llama/ggml/include" "$src/bench_q35.cpp" \
    "$build/src/libllama.a" "$build/ggml/src/libggml.a" "$build/ggml/src/libggml-cpu.a" \
    "$build/ggml/src/libggml-base.a" -fopenmp -ldl -o peer
