#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
mkdir -p build/pack
pt=build/pack/stories260K.pt
if [ ! -f "$pt" ]; then
    tmp=$(mktemp build/pack/download.XXXXXX)
    trap 'rm -f "$tmp"' EXIT
    curl --proto '=https' -fLsS --retry 2 --max-time 90 --max-filesize 1061090 \
        https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K/stories260K.pt -o "$tmp"
    printf '%s  %s\n' 'eec953f9d0f139e894ef8996302680e64b24813c7a98425424f5c85f7cf4abb1' "$tmp" | shasum -a 256 -c -
    mv "$tmp" "$pt"
    trap - EXIT
fi
python3 experiments/pack/pack.py "$pt" build/pack/weights.f32
# The published .bin serves only as an independent oracle after conversion.
experiments/tiny/fetch.sh
python3 experiments/pack/test_pack.py
