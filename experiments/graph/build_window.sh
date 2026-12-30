#!/bin/bash
set -euo pipefail
root=${1:-build/capture/e104}
test -s "$root/window.inc"
{
    echo 'constexpr auto windowSource=R"MSL('
    cat experiments/graph/window.metal
    echo ')MSL";'
} > "$root/window_msl.inc"
xcrun clang++ -std=c++20 -O2 -ffp-contract=off -fobjc-arc -framework Metal -framework Foundation \
    -iquote "$root" experiments/graph/window.mm -o "$root/window"
shasum -a 256 "$root"/{graph.inc,prefill.inc,window.inc,window}
