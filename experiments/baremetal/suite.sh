#!/usr/bin/env bash
# Run in a new results directory on the x86 Linux build host. No VM management or SSH.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
packages=$(realpath "$1")
cases=$(realpath "$2")
mkdir "$3"
cd "$3"
exec > >(tee trace.log) 2>&1
trap 'echo "Suite exit=$?"' EXIT
export QEMU_TEST=1
date -u
g++ --version | head -1
qemu-system-x86_64 --version | head -1
sha256sum "$src"/*.{py,c,cpp,sh,hpp} "$src"/../freestanding/{guest.cpp,request.h}
python3 -B "$src/test_profiles.py"
g++ -O2 -std=c++20 -msse2 "$src/accuracy.cpp" -o accuracy
./accuracy
"$src/image.sh" --probe probe
for cpu in qemu64 max; do
    python3 -B "$src/boot_test.py" probe --cpu "$cpu" --probe
    grep -q 'access = "unavailable"' "probe/$cpu.toml"
done
for name in pythia70m smollm2 qwen3; do
    pkg="$packages/$name"
    req="$cases/$name/2.req"
    sha256sum "$pkg"/{layout.h,guest.json,program.inc} "$req"
    for cpu in qemu64 max; do
        target="probe/$cpu.toml"
        arch=$(python3 -B "$src/hardware.py" "$target")
        dir="$name-$arch"
        "$src/image.sh" "$pkg" "$req" "$dir" "$target"
        if [[ "$cpu" == max ]]; then
            [[ $arch == avx2 ]]
            python3 -B "$src/boot_test.py" "$dir" "$pkg" "$req" --negative
        else
            [[ $arch == sse2 ]]
        fi
        # Host execution requires native ISA support independently of the guest.
        if [[ $arch == avx2 ]]; then
            for flag in avx avx2 fma f16c; do grep -qw "$flag" /proc/cpuinfo; done
        fi
        python3 -B "$src/compare.py" "$pkg" "$cases/$name" "$dir/host"
        python3 -B "$src/boot_test.py" "$dir" "$pkg" "$req" --cpu "$cpu"
    done
done
bash "$src/gpu.sh" gpu
