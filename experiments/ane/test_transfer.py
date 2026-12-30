"""Synthetic records only. Exercise the E56 analyzer without measuring hardware."""
from unittest.mock import patch
import unittest
import transfer as t


def example(name):
    marker = "ANE runtime" if name=="ANE" else name
    records = ["E51 FP16_cast count=131072 rel_l2=0.0001 max_abs=0.01",
               "E51 weight_scale=1024 exact_weight_recovery=2097152",
               f"E51 {name}_basis count=131072 rel_l2=0 max_abs=0",
               f"E51 {name}_dense count=131072 rel_l2=0.00001 max_abs=0.01"]
    for i in range(15):
        phases = "0 100 0 100" if name=="CPU" else f"{i+1} 100 {15-i} 116"
        records.append(f"phase {name} {i} {phases}")
    return records + [f"E51 {marker} PASS repeated basis identical"]


class Review(unittest.TestCase):
    def test_backends(self):
        for name in t.ORDER:
            stats = t.stats(t.parse(name, example(name)))
            self.assertEqual(stats[-1], (100,100) if name=="CPU" else (116,116))
            self.assertEqual(stats[-2], (0,0) if name=="CPU" else (16,16))

    def test_corruption(self):
        lines = example("Metal")
        for bad in (lines[:-1], lines[:4]+lines[5:], lines[:-2]+lines[-1:],
                    lines[:5]+lines[4:], lines[1:], lines[:2]+lines[3:]):
            with self.assertRaises(ValueError):
                t.parse("Metal", bad)
        for source, replacement in (("Metal 0", "ANE 0"), ("1 100 15 116", "1 nan 15 116"),
                                    ("1 100 15 116", "0 101 15 116"), ("116", "117"),
                                    ("1 100 15 116", "-1 102 15 116"),
                                    ("rel_l2=0.00001", "rel_l2=0.1"), ("1024", "1")):
            with self.assertRaises(ValueError):
                t.parse("Metal", [line.replace(source,replacement) for line in lines])

    def test_interruption(self):
        with patch.dict(t.os.environ,WITH_ANE="1"), patch.object(t, "fixture"), \
                patch.object(t, "snapshot", side_effect=[None,RuntimeError("training")]), \
                patch.object(t.subprocess, "run") as launch, patch("builtins.print"):
            launch.return_value.stdout="\n".join(example("CPU"))
            with self.assertRaisesRegex(RuntimeError, "training"):
                t.run()
            self.assertEqual(launch.call_count,1)

    def test_training(self):
        with patch.dict(t.os.environ,WITH_ANE="1"), patch.object(t, "fixture"), \
                patch.object(t, "idle_required", side_effect=RuntimeError("training")), \
                patch.object(t.subprocess, "run") as launch, patch("builtins.print"):
            with self.assertRaisesRegex(RuntimeError, "training"):
                t.run()
            launch.assert_not_called()


if __name__=="__main__":
    unittest.main()
