"""Check packed bytes, transport-order independence, and rejection paths."""
import json
from pathlib import Path
import struct
import unittest

import pack


def safetensors(header, payload):
    text = json.dumps(header).encode("utf8")
    text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text + payload


class PackTests(unittest.TestCase):
    pt = Path("build/pack/stories260K.pt").read_bytes()
    oracle = Path("models/tiny/stories260K.bin").read_bytes()[28:28+pack.PACKED_SIZE]

    def test_original(self):
        self.assertEqual(Path("build/pack/weights.f32").read_bytes(), self.oracle)
        self.assertEqual(pack.pack(pack.from_pt(self.pt)), self.oracle)
        with self.assertRaisesRegex(ValueError, "checksum"):
            pack.from_pt(self.pt[:-1])

    def test_safetensors(self):
        tensors = pack.from_pt(self.pt)
        header, payload = {}, bytearray()
        for name, shape, _ in reversed(list(pack.layout())):
            start = len(payload)
            payload.extend(tensors[name])
            header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(payload)])
        src = safetensors(header, payload)
        self.assertEqual(pack.pack(pack.from_safetensors(src)), self.oracle)
        with self.assertRaises(ValueError):
            pack.from_safetensors(src[:-1])
        key = "tok_embeddings.weight"
        for field, wrong in [("dtype", "F16"), ("shape", [64, 512]), ("data_offsets", [0, 131072])]:
            changed = {**header, key: {**header[key], field: wrong}}
            with self.subTest(field=field), self.assertRaises(ValueError):
                pack.from_safetensors(safetensors(changed, payload))
        del header[key]
        with self.assertRaises(ValueError):
            pack.from_safetensors(safetensors(header, payload))


if __name__ == "__main__":
    unittest.main()
