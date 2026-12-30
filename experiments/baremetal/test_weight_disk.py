"""Exercise provider boundaries without allocating a multi-GiB fixture."""
from pathlib import Path
import tempfile
import unittest
import zlib

from disk_crc import emit, provider_sectors
from session_vm import weight_disk


class WeightDiskTests(unittest.TestCase):
    def test_extents(self):
        self.assertEqual(provider_sectors(1 << 32), 1 << 23)
        self.assertEqual(provider_sectors((1 << 32)+1), (1 << 23)+1)
        self.assertEqual(provider_sectors(6 << 30), 6 << 21)
        for size in (-1, 0, (6 << 30)+1):
            with self.assertRaisesRegex(ValueError,"weight extent"):
                provider_sectors(size)

    def test_sector_padding_and_crc(self):
        for size in (1,511,512,513,1048577):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                data = root/"data.bin"
                raw = bytes([123])*size
                data.write_bytes(raw)
                header = root/"crc.h"
                emit(data,header)
                self.assertEqual(header.read_text().splitlines()[:2],[
                    f"#define PROVIDER_SECTORS {(size+511)//512}",
                    f"#define EXPECTED_CRC {hex(zlib.crc32(raw))}u"])
                with weight_disk(root) as image:
                    self.assertEqual(image==data, size%512==0)
                    self.assertEqual(image.read_bytes(),raw+bytes(-size%512))
                if image!=data:
                    self.assertFalse(image.exists())
                self.assertEqual(data.read_bytes(),raw)
