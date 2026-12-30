#!/usr/bin/env bash
# Build a regular disk image for the isolated virtual machine only.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
pkg=$(realpath "${1:?portable package}")
profile=$(realpath "${3:?target profile}")
arch=$(python3 -B "$src/hardware.py" "$profile" --layout "$pkg/layout.h")
if [[ $arch == avx512f ]]; then echo "AVX-512 requires UEFI"; exit 1; fi
provider=
if [[ $# == 4 ]]; then provider=$(realpath "$4"); fi
mkdir "${2:?fresh output directory}"
cd "$2"
python3 -B - "$src" "$pkg" "$provider" <<'PY'
from pathlib import Path
import re,sys,hashlib
sys.path.insert(0,sys.argv[1])
from compare import metadata,require
p=Path(sys.argv[2])
meta=metadata(p)
require(meta.get('parallel_rows') and meta.get('prompt_tile')==4 and
        not any(meta.get(k) for k in ('batch_size','draft_screen','decode_probe','verify4')),'expected E568')
v={k:int(n) for k,n in re.findall(r'constexpr size_t (\w+)=(\d+);',(p/'layout.h').read_text())}
require(v['weightBytes']==(p/'data.bin').stat().st_size and 0<v['weightBytes']<v['dataBytes']<2**31
        and v['scoreBytes']==meta['vocab']*4,'flat layout')
with open('image.h','x') as f:
    for name in ('weightBytes','dataBytes','scoreOffset','scoreBytes'):
        print('#define',re.sub('([A-Z])',r'_\1',name).upper(),v[name],file=f)
if sys.argv[3]:
    size=v['weightBytes']
    disk=Path(sys.argv[3])
    padded=(size+511)&~511
    require(padded<=v['dataBytes'] and disk.is_file() and disk.stat().st_size==1052672+padded,'provider size')
    with disk.open('rb') as f,open('samples.h','x') as h:
        f.seek(1052672)
        digest=hashlib.sha256()
        remaining=size
        while remaining:
            block=f.read(min(remaining,1<<20))
            require(bool(block),'provider truncated')
            digest.update(block)
            remaining-=len(block)
        require(digest.hexdigest()==meta['files']['data.bin'] and f.read()==bytes(padded-size),'provider weights')
        print('#define PROVIDER_SECTORS',disk.stat().st_size//512,file=h)
        print('static const struct { UINT32 offset; UINT64 value; } samples[]={',file=h)
        for i in range(32):
            off=8*((size//8-1)*i//31)
            f.seek(1052672+off)
            print('{%d,%dULL},'%(off,int.from_bytes(f.read(8),'little')),file=h)
        print('};',file=h)
PY
"$src/native.sh" "$pkg" . "$arch"
flags=(-DAIOS_FLAT -DAIOS_TEAM -DAIOS_SERIAL)
if [[ -n $provider ]]; then flags+=(-DAIOS_VIRTIO_READ); fi
if [[ $arch == avx2 ]]; then flags+=(-DAIOS_AVX2); fi
T=${T:-/usr}
gcc -c "$src/ap.S" -o ap.o
gcc -I. -I"$T/include/efi" -I"$T/include/efi/x86_64" -O2 -ffreestanding -fno-pie \
    -fno-stack-protector -mno-red-zone -fno-strict-aliasing -mgeneral-regs-only \
    -Wall -Werror "${flags[@]}" -c "$src/boot.c" -o boot.o
ld -nostdlib -T "$src/flat.ld" -o payload.elf boot.o engine.o ap.o
objcopy -O binary payload.elf payload.bin
test "$(stat -c %s payload.bin)" -le 1048576
truncate -s 1048576 payload.bin
gcc -I. "${flags[@]}" -c "$src/flat.S" -o flat.o
ld -nostdlib --oformat binary -Ttext 0x7c00 -o loader.bin flat.o
test "$(stat -c %s loader.bin)" = 4096
if [[ -n $provider ]]; then
    cat loader.bin payload.bin > disk.img
else
    cat loader.bin payload.bin "$pkg/data.bin" > disk.img
fi
truncate -s %512 disk.img
sha256sum loader.bin payload.elf engine.o disk.img
