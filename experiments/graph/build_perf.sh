#!/bin/bash
set -euo pipefail
dir=build/capture/perf
mkdir -p "$dir"
py=build/capture/env/bin/python
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
"$py" -B -u experiments/graph/control_gguf.py
"$py" -B -c 'import numpy as np; np.savez("build/capture/perf/start.npz",input_ids=np.array([[785]],dtype="int64"))'
image=$(mktemp -d "$dir/trial.XXXXXXXX")/image
"$py" -B -u experiments/graph/compiler.py models/qwen3 "$dir/start.npz" "$image" --context 16
xcrun clang++ -std=c++20 -O2 -ffp-contract=off -fobjc-arc -framework Metal -framework Foundation \
  -DAIOS_BENCHMARK -iquote "$image" experiments/graph/run.mm -o "$image/timed"
xcrun clang++ -std=c++20 -O3 -fobjc-arc -framework Metal -framework Foundation \
  -DAIOS_AOT -mcpu=native -mmacosx-version-min=26.0 -iquote build/aot/qwen -iquote experiments/qwen \
  experiments/graph/control.mm -o "$dir/specialized"
llama=/opt/homebrew/opt/llama.cpp
ggml=/opt/homebrew/opt/ggml
xcrun clang++ -x c++ -std=c++20 -O3 -Wno-deprecated-declarations -I"$llama/include" -I"$ggml/include" \
  experiments/graph/control.mm -L"$llama/lib" -L"$ggml/lib" -lllama -lggml -lggml-base -o "$dir/external"
echo "$image" > "$dir/current"
echo "Timed image $image"
shasum -a 256 "$image/run" "$image/timed" "$image/graph.inc" "$dir/specialized" "$dir/external"
