#!/bin/bash
# Restrict profiling to the isolated query projection process. Keep native traces local.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ ${WITH_ANE:-0} == 1 ]] || { echo 'WITH_ANE=1 required'; exit 1; }
digest=$(shasum -a 256 build/ane/query.bin | cut -d' ' -f1)
[[ $digest == a0e872474d1b4da0154dec1f4c795f21309d53a4e1f7cedb9da1cd72511c999b ]] || {
    echo "Run VM_STAGE=query scripts/trace.sh to prepare the checked Qwen3 fixture"; exit 1;
}
echo "Qwen3 full query $digest"
dir=$(mktemp -d build/ane/placement.XXXXXX)
echo "Local capture $dir"
xcrun xctrace record --no-prompt --env "AIOS_PLACEMENT_ROOT=$PWD" --env AIOS_PROJECTION_TIMING=0 --template "Core ML" --instrument "Neural Engine" --output "$dir/query.trace" \
  --target-stdout "$PWD/$dir/program.txt" --time-limit 15s \
  --launch -- "$PWD/build/ane/query" --ane --scaled > "$dir/record.txt" 2>&1 || {
    tail -6 "$dir/record.txt"; exit 1;
}
grep -E '^E56 query PID=|^E51 ' "$dir/program.txt"
grep -qF 'E51 ANE runtime PASS' "$dir/program.txt"
xcrun xctrace export --input "$dir/query.trace" --toc --output "$dir/toc.xml" > "$dir/export.log" 2>&1
xcrun xctrace export --input "$dir/query.trace" \
    --xpath '/trace-toc/run[@number="1"]/data/table[@schema="ane-hw-intervals"]' \
    --output "$dir/hw.xml" >> "$dir/export.log" 2>&1
python3 -B experiments/ane/placement.py "$dir"
