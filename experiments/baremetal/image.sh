#!/usr/bin/env bash
# Build only a new regular file in a fresh directory. Never touch a block device.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
if [[ $1 == --probe ]]; then
    mkdir "${2:?new directory}"
    cd "$2"
    flags=(-DPROBE_ONLY)
    objects=()
    mib=64
else
    pkg=$(realpath "$1")
    if grep -q '^#define AIOS_DRAFT_SCREEN 1' "$pkg/program.inc"; then
        echo 'draft screen is native-only'
        exit 1
    fi
    prompt_words=512
    if grep -q '^#ifndef AIOS_LONG_REQUEST' "$pkg/program.inc"; then prompt_words=2048; fi
    if grep -q '^#ifndef AIOS_XL_REQUEST' "$pkg/program.inc"; then prompt_words=8192; fi
    if [[ "$2" != --serial ]]; then
        req=$(realpath "$2")
        [[ $(stat -c %s "$req") == $((4*(prompt_words+69))) ]]
    fi
    profile=$(realpath "${4:-$src/targets/q35.toml}")
    arch=$(python3 -B "$src/hardware.py" "$profile" --layout "$pkg/layout.h")
    mkdir "${3:?new directory}"
    cd "$3"
    cp "$profile" target.toml
    peak=$(python3 -B "$src/hardware.py" target.toml --peak-for "$pkg/guest.json")
    "$src/native.sh" "$pkg" . "$arch" "$peak"
    python3 -B - "$src" "$pkg" <<'PY'
import sys, re
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from compare import metadata,require
p=Path(sys.argv[2])
meta=metadata(p)
values={k:int(v) for k,v in re.findall(r'constexpr size_t (\w+)=(\d+);',(p/'layout.h').read_text())}
require(values['weightBytes']==(p/'data.bin').stat().st_size and values['scoreBytes']==meta['vocab']*4,'layout')
if meta.get('verify4'):
    require(meta['prompt_tile']==4 and not meta.get('batch_size'),'verify tile')
    Path('verify4').touch()
if meta.get('decode_probe'):
    Path('decode-probe').touch()
if meta.get('batch_size'):
    require(meta['batch_size']==4 and values['batchStride']>0 and
            values['scoreOffset']+values['scoreBytes']+3*values['batchStride']<=values['dataBytes'],'batch layout')
    Path('batch4').touch()
if meta.get('parallel_rows'):
    Path('parallel').touch()
with open('image.h','x') as f:
    keys=['weightBytes','dataBytes','scoreOffset','scoreBytes']
    if meta.get('batch_size'):
        keys.append('batchStride')
    for key in keys:
        print('#define',re.sub('([A-Z])',r'_\1',key).upper(),values[key],file=f)
PY
    flags=("-DPROMPT_WORDS=$prompt_words")
    objects=(engine.o)
    if [[ ${CONTEXT_BENCH:-0} == 1 ]]; then flags+=(-DAIOS_CONTEXT_BENCH); fi
    if [[ ${AIOS_DIRECT:-0} == 1 ]]; then
        [[ -e parallel && "$2" == --serial && ${AIOS_PRIVATE_MAP:-0} == 1 ]] || exit 1
        flags+=(-DAIOS_DIRECT -DAIOS_VIRTIO_READ)
        python3 -B "$src/disk_crc.py" "$pkg/data.bin" storage.h
        if [[ ${AIOS_MACHINE:-0} == 1 ]]; then
            python3 -BS "$src/machine_image.py" "$pkg"
            if [[ -f "$pkg/search.h" ]]; then
                cp "$pkg/search.h" search.h
                flags+=(-DAIOS_SEARCH)
            fi
            if [[ -f "$pkg/guest-text.json" ]]; then
                cp "$pkg/codec.bin" .
                gcc -c "$src/codec_data.S" -o codec_data.o
                g++ -std=c++17 -O2 -ffreestanding -fno-builtin -fpic -mno-red-zone \
                    -mgeneral-regs-only -fno-stack-protector -fno-rtti -fno-exceptions \
                    -fno-asynchronous-unwind-tables -Wall -Werror -I"$pkg" \
                    -c "$src/guest_text.cpp" -o guest_text.o
                objects+=(guest_text.o codec_data.o)
                flags+=(-DAIOS_GUEST_TEXT)
            fi
            touch machine
        fi
        touch direct
    fi
    if [[ "$arch" == avx2 || "$arch" == avx512f ]]; then flags+=(-DAIOS_AVX2); fi
    if [[ "$arch" == avx512f ]]; then flags+=(-DAIOS_ZMM); fi
    if [[ -e parallel ]]; then
        flags+=(-DAIOS_TEAM)
        apflags=()
        if [[ ${AIOS_PRIVATE_MAP:-0} == 1 ]]; then apflags+=(-DAIOS_PRIVATE_MAP); fi
        gcc "${apflags[@]}" -c "$src/ap.S" -o ap.o
        objects+=(ap.o)
    fi
    if [[ "$2" == --serial ]]; then
        [[ -e parallel ]] || { echo "serial requires parallel rows"; exit 1; }
        flags+=(-DAIOS_SERIAL)
        if [[ -e verify4 ]]; then flags+=(-DAIOS_VERIFY4); fi
    fi
    if [[ -e batch4 && "$2" != --serial ]]; then
        echo 'batch4 requires a serial build'
        exit 1
    fi
    if [[ -e decode-probe ]]; then
        [[ "$2" == --serial ]] || { echo 'decode probe requires a serial build'; exit 1; }
        flags+=(-DAIOS_DECODE_PROBE)
    fi
    mib=$(( $(stat -c %s "$pkg/data.bin") / 1048576 + 64 ))
    if [[ -e direct ]]; then mib=64; fi
fi
if [[ ${AIOS_PRIVATE_MAP:-0} == 1 ]]; then
    [[ ${QEMU_TEST:-0} == 1 ]] || { echo 'private map requires QEMU test'; exit 1; }
    flags+=(-DAIOS_PRIVATE_MAP)
    touch private-map
fi
T=${T:-/usr}
if [[ "${QEMU_TEST:-0}" == 1 ]]; then flags+=(-DQEMU_TEST); fi
gcc -I. -I"$T/include/efi" -I"$T/include/efi/x86_64" -DGNU_EFI_USE_MS_ABI \
    -O2 -ffreestanding -fpic -fshort-wchar -fno-stack-protector -mno-red-zone -maccumulate-outgoing-args \
    -fno-strict-aliasing -mgeneral-regs-only -Wall -Werror "${flags[@]}" -c "$src/boot.c" -o boot.o
ld -nostdlib -znocombreloc -T "$T/lib/elf_x86_64_efi.lds" -shared -Bsymbolic --no-undefined \
   "$T/lib/crt0-efi-x86_64.o" boot.o "${objects[@]}" -L"$T/lib" -lgnuefi -o app.so
objcopy -j .text -j .data -j .dynamic -j .dynsym -j .reloc -j .rela --target=efi-app-x86_64 app.so BOOTX64.EFI
if [[ ! -e machine ]]; then
truncate -s "$((mib+2))M" disk.img
printf 'label: gpt\nstart=2048,size=%s,type=U\n' "$((mib*2048))" | sfdisk --quiet disk.img
fi
mformat -i disk.img@@1048576 -F -T "$((mib*2048))" -H 2048 ::
fs="disk.img@@1048576"
mmd -i "$fs" ::EFI ::EFI/BOOT
mcopy -i "$fs" BOOTX64.EFI ::EFI/BOOT/
if [[ $1 != --probe ]]; then
    if [[ ! -e direct ]]; then mcopy -i "$fs" "$pkg/data.bin" ::DATA.BIN; fi
    if [[ $2 != --serial ]]; then mcopy -i "$fs" "$req" ::REQ.BIN; fi
fi
sfdisk --verify disk.img
sha256sum disk.img BOOTX64.EFI
