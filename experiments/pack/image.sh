#!/bin/sh
# Called by make image. Build and exercise a source-free, device-specific bundle.
set -eu
cd "$(dirname "$0")/../.."
experiments/pack/run.sh
./build/decode --export
python3 experiments/pack/library.py
dir=build/pack/image
mkdir -p "$dir"
cp build/decode build/pack/weights.f32 build/pack/decode.archive build/pack/decode.metallib models/tiny/tok512.bin "$dir/"
(
    cd "$dir"
    file decode.archive
    ./decode --image . --compile-fork example.fork 'One day' Lily Tim 8 8 128
    shasum -a 256 weights.f32 tok512.bin decode.metallib decode.archive decode example.fork > SHA256SUMS
    shasum -a 256 -c SHA256SUMS
    ./decode --image . --run-fork example.fork > ../replay.txt
    ./decode --image . --fork 'One day' Lily Tim > ../direct.txt
    cmp ../direct.txt ../replay.txt
    cat ../replay.txt
    head -c 2000 example.fork > ../invalid.fork
    if ./decode --image . --run-fork ../invalid.fork > ../invalid.log 2>&1; then
        echo 'E14 FAIL accepted truncated program' >&2
        exit 1
    fi
    grep -q 'truncated' ../invalid.log
    echo 'E14 PASS saved plan matches direct execution and truncated plan rejected'
    ./decode --image . --prompt 'Once upon a time' 12
    text=$(./decode --image . --prompt Lily 240)
    blocks=$(./decode --image . --prompt Lily 240 1+32)
    test -n "$text" && test "$text" = "$blocks" || exit 1
    echo "E12 PASS streamed and whole continuations agree"
)
"$dir/decode" --image "$dir"
# A valid but unrelated archive must not trigger transparent runtime compilation.
./build/archive
negative=build/pack/negative
mkdir -p "$negative"
cp "$dir"/weights.f32 "$dir"/decode.metallib "$dir"/tok512.bin "$negative/"
cp build/projection.archive "$negative/decode.archive"
if "$dir/decode" --image "$negative" --prompt Lily 16 > "$negative/test.log" 2>&1; then
    echo "E12 FAIL unexpected archive hit" >&2
    exit 1
fi
grep -q 'FAIL pipeline creation failed' "$negative/test.log" || { cat "$negative/test.log"; exit 1; }
echo 'E12 PASS unrelated projection archive rejected at pipeline creation'
