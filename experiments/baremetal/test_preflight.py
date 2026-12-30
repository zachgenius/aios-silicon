from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from preflight import report


class Probe(unittest.TestCase):
    def test_probe(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"q35.uart"
            frame = (b"AIOS LOADER\r\nAIOS DISPLAY 123 456\r\nAIOS EXIT_OK\r\nAIOS CPU sse2\r\n"
                     b"AIOS MAP 80 524288 262144\r\nAIOS PROBE DONE\r\n")
            path.write_bytes(frame)
            result = report(path, 1 << 30)
            self.assertFalse(result["physical_boot_enabled"])
            self.assertTrue(result["physical_blockers"])
            self.assertEqual(result["profile"]["memory_mib"], 2048)
            self.assertEqual(result["profile"]["gpu"][0]["access"], "unavailable")
            with self.assertRaisesRegex(ValueError,"largest"):
                report(path, (1 << 30)+1)
            for bad in (frame[:-4], frame*2, frame.replace(b"524288",b"1000"),
                        frame.replace(b"80 ",b"0 "), frame.replace(b"sse2",b"avx"),
                        frame.replace(b"EXIT_OK",b"ERROR")):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    report(path)

    def test_private_map(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"cold.uart"
            frame = (b"AIOS LOADER\r\nAIOS EXIT_OK\r\nAIOS CPU sse2\r\n"
                     b"AIOS PRIVATE 133 5\r\nAIOS MAP 116 248497 239470\r\nAIOS PROBE DONE\r\n")
            path.write_bytes(frame)
            self.assertEqual(report(path)["private_map"], dict(mapped_pages=133, table_pages=5))
            self.assertFalse(report(path)["trap_recovered"])
            path.write_bytes(frame.replace(b"AIOS MAP",b"AIOS RECOVERED UD 6\r\nAIOS MAP"))
            self.assertTrue(report(path)["trap_recovered"])
            for bad in (b"0 5", b"100 3", b"10 50", b"133", b"133 5\r\nAIOS PRIVATE 133 5"):
                path.write_bytes(frame.replace(b"133 5", bad))
                with self.assertRaises(ValueError):
                    report(path)
