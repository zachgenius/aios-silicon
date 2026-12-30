"""Build CRC-32 constants for an untrusted-transfer check on a trusted disk."""
from pathlib import Path
import sys
import zlib


def table_entry(i):
    for _ in range(8):
        i = (i >> 1) ^ (0xedb88320 if i & 1 else 0)
    return str(i)+"u"


def provider_sectors(size):
    if size <= 0 or size > (6 << 30):
        raise ValueError("weight extent")
    return (size + 511) // 512


def emit(data, dest):
    crc = 0
    sectors = provider_sectors(data.stat().st_size)
    with data.open("rb") as src:
        while block := src.read(1<<20):
            crc = zlib.crc32(block, crc)
    with dest.open("x") as out:
        print("#define PROVIDER_SECTORS", sectors, file=out)
        print("#define EXPECTED_CRC", hex(crc)+"u", file=out)
        print("static const UINT32 crc_table[]={"+",".join(map(table_entry, range(256)))+"};",file=out)


if __name__ == "__main__":
    emit(*map(Path,sys.argv[1:]))
