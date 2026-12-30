#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
d=$1
mkdir -p "$d"
python3 -B "$src/projection.py" "$src/targets/simulation.toml" "$d"
if [[ $(uname) == Darwin ]]; then
    python3 -B "$src/offline.py" "$d" "${LLVM_BIN:-/opt/homebrew/opt/llvm/bin}"
    xcrun clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -framework Metal "$src/metal.mm" -o "$d/metal"
    cat "$src/targets/arm64.toml" > "$d/apple.toml"
    "$d/metal" >> "$d/apple.toml"
    python3 -B "$src/projection.py" "$d/apple.toml" "$d"
    "$d/metal" "$d/apple.metal" "$d/apple.in" "$d/apple.expected"
else
    T=${T:-/usr}
    export VK_DRIVER_FILES="$T/share/vulkan/icd.d/lvp_icd.json"
    g++ -std=c++20 -O2 -I"$T/include" "$src/vulkan.cpp" -L"$T/lib/x86_64-linux-gnu" -lvulkan -o "$d/vk"
    for f in "$d"/*.comp; do
        base=${f%.comp}
        glslangValidator -V "$f" -o "$base.spv"
        spirv-val "$base.spv"
        "$d/vk" "$base.spv" "$base.in" "$base.expected"
    done
fi
