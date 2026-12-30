"""Check E20's pinned image, control results, numeric bounds and timing arithmetic."""
import csv
import math
from pathlib import Path
from statistics import median
import sys

SHA = "6ad4a1a9eba0acda60580be3e4f26a95c1f822793230539331d63b0acfa9797b"
FIXTURES = {
    "raw": (5, "length", [12095, 13, 576, 6722, 315, 15344, 374, 21718, 13, 576, 6722, 315]),
    "chat": (25, "eos", [17, 488, 220, 17, 284, 220, 19, 2303, 16141, 25, 220, 19, 151645]),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def review(text):
    lines = text.splitlines()
    check(lines[-1:] == ["Suite exit=0"] and "Clean working tree" in lines, "incomplete or dirty trace")
    for marker in ("E20 Qwen/Qwen3-0.6B revision=c1899de289a04d12100db370d81485cdf75e47ca",
                   f"E20 compiled tensors=311 layers=28 bytes=1192099840 parameters=596049920 sha256={SHA}",
                   f"strict_archive_hits=8 SIMD=32 weights=1192099840 KV=29360128 BF16/FP32 sha256={SHA}",
                   "E20 PASS seven malformed", "E20 PASS standalone", "E20 PASS tokenizer",
                   "E20 PASS length, EOS", "E20 PASS nine native", "otool -L build/qwen/qwen"):
        check(sum(marker in s for s in lines) == 1, f"missing or duplicate {marker}")
    seen = set()
    steps = 0
    for line in lines:
        if not line.startswith("E20 parity="):
            continue
        row = dict(item.split("=") for item in line.split()[1:])
        name = row["parity"]
        check(name in FIXTURES and name not in seen, "unknown or duplicate case")
        seen.add(name)
        prompt, stop, ids = FIXTURES[name]
        check(list(map(int, row["ids"].rstrip(",").split(","))) == ids, "greedy ID drift")
        n = prompt + len(ids) - 1
        check(tuple(int(row[k]) for k in ("prompt", "generated", "positions", "layers", "logits"))
              == (prompt, len(ids), n, n*28, n*151936) and row["stop"] == stop, "bad counts or stop")
        check(all(0 <= float(row[k]) < 1e-3 for k in ("max_layer", "max_logits")), "numeric mismatch")
        steps += n
    check(seen == set(FIXTURES), "missing parity run")
    rows = list(csv.DictReader(line for line in lines if line.startswith("qtime,")))
    check(len(rows) == 9, "missing timed trial")
    for i, row in enumerate(rows):
        check(tuple(int(row[k]) for k in ("trial", "prompt", "generated", "commands"))
              == (i, 5, 12, 12), "wrong workload")
        first, total, gpu, rate = (float(row[k]) for k in ("first_ms", "total_ms", "gpu_ms", "decode_tps"))
        check(0 < first < total and 0 < gpu <= total and all(map(math.isfinite, (total, rate)))
              and math.isclose(rate, 11000/(total-first), rel_tol=1e-6), "invalid timing")
    print(f"{steps} positions, {steps*28} layer vectors, {steps*151936} logits")
    for key in ("first_ms", "total_ms", "gpu_ms", "decode_tps"):
        data = [float(row[key]) for row in rows]
        print(f"{key} median {median(data):.3f}, range {min(data):.3f} to {max(data):.3f}")


if __name__ == "__main__":
    for trace in sys.argv[1:]:
        print(trace)
        review(Path(trace).read_text())
