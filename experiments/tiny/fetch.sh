#!/bin/sh
# Download data only. Verify both cached and fresh inputs on every invocation.
set -eu
cd "$(dirname "$0")/../.."
mkdir -p models/tiny
cd models/tiny
base=https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K

fetch() {
    dest=$1
    expected=$2
    if [ -f "$dest" ]; then
        printf '%s  %s\n' "$expected" "$dest" | shasum -a 256 -c -
        return
    fi
    tmp=$(mktemp ./download.XXXXXX)
    trap 'rm -f "$tmp"' EXIT
    curl --proto '=https' -fLsS --retry 2 --max-time 90 "$base/$dest" -o "$tmp"
    printf '%s  %s\n' "$expected" "$tmp" | shasum -a 256 -c -
    mv "$tmp" "$dest"
    trap - EXIT
}
fetch stories260K.bin b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696
fetch tok512.bin 037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312
