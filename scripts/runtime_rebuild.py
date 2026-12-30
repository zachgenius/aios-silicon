"""E585. Rebuild the real guest from a substitute causal graph with no checkpoint."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
BM = EXP / "baremetal"
sys.path[:0] = [str(EXP / p) for p in ("freestanding", "baremetal", "graph")]
from build import arena_layout, digest, link
from compare import ABI, require
from ir import Graph
from memory import layout
from state import transition
from typed_ops import render

CAPACITY, WIDTH, VOCAB = 16, 16, 32
PROMPT = [2, 9, 4]
LIMIT = 6
NO_EOS = 0xffffffff


def fixture():
    # Exactly representable dyadic numbers. No random state or private inputs.
    i, j = np.indices((VOCAB, WIDTH))
    x = ((i * 13 + j * 7 + i * j * 3) % 23 - 11) / 16
    w = ((i * 17 + j * 11 + i * j * 5) % 29 - 14) / 16
    return x.astype("<f4"), w.astype("<f4")


def fixture_graph(capacity=CAPACITY, *, hidden_width=None):
    g = Graph()
    ids = g.input("input_ids", (1, 1), "int64")
    pos = g.input("position", (1,), "int64")
    mask = g.input("mask", (1, 1, 1, capacity), "float32")
    kv = [g.input(f"state_{n}", (1, 1, capacity, WIDTH), "float32") for n in range(2)]
    embedding, head = map(g.constant, fixture())
    x = g.emit("embedding", [embedding, ids], (1, 1, WIDTH), None)
    row = x.view((1, 1, 1, WIDTH))
    key, value = [g.emit("index_copy", [state, pos, row], state.shape, None) for state in kv]
    dots = g.emit("cache_scores", [row, key, pos], mask.shape, None)
    masked = g.point("add", dots, mask)
    attention = g.emit("softmax", [masked], mask.shape, None, axis=3)
    y = g.emit("cache_values", [attention, value, pos], row.shape, None)
    hidden = y.view(x.shape)
    if hidden_width is not None:
        # An identity through a wider hidden layer exercises both projection schedules.
        up = g.constant(np.eye(hidden_width, WIDTH, dtype=np.float32))
        down = g.constant(np.eye(WIDTH, hidden_width, dtype=np.float32))
        wide = g.emit("linear", [hidden, up], (1, 1, hidden_width), None)
        hidden = g.emit("linear", [wide, down], x.shape, None)
    scores = g.emit("linear", [hidden, head], (1, 1, VOCAB), None)
    g.outputs.update(logits=scores, key=key, value=value)
    return g


def generate(pkg, *, parallel=False):
    pkg.mkdir()
    g = fixture_graph()
    scores = g.outputs["logits"]
    pairs = transition(g, CAPACITY)
    encoded = {}
    for slot, a in g.constants.items():
        bf = (a.view("<u4") >> 16).astype("<u2")
        require(np.array_equal(bf.astype("<u4") << 16, a.view("<u4")), "lossy fixture")
        encoded[slot] = bf.tobytes()
    plan = layout(g, {i: ("bf16", len(b)) for i, b in encoded.items()}, pairs=pairs)
    (pkg / "program.inc").write_text(render(g, plan, pairs, CAPACITY, parallel=parallel))
    data = pkg / "data.bin"
    with data.open("xb") as f:
        for slot, b in encoded.items():
            f.seek(plan["slots"][slot]["offset"])
            f.write(b)
        f.truncate(plan["constant_bytes"])
    return (plan["constant_bytes"], plan["state_base"], plan["state_stride"],
            plan["slots"][scores.slot]["offset"], scores.size)


def request(ids, count=LIMIT, eos=NO_EOS):
    return ABI.pack(len(ids), count, eos, 0, 0, *ids, *([0] * (576 - len(ids))))


def reference(ids, n):
    x, head = (v.astype(np.float64) for v in fixture())
    seq = list(ids)
    for _ in range(n):
        rows = x[seq]
        dots = rows @ rows[-1]
        prob = np.exp(dots - dots.max())
        scores = head @ ((prob / prob.sum()) @ rows)
        seq.append(int(scores.argmax()))
    return seq[len(ids):], scores


def verify(cmd):
    def call(msg, expected_status=0):
        p = subprocess.run(cmd, input=msg, capture_output=True, timeout=150)
        require(p.returncode == 0, p.stderr.decode(errors="replace")[-500:])
        header = ABI.unpack_from(p.stdout)
        n, status = header[3:5]
        require(status == expected_status and n <= LIMIT, "response header")
        require(len(p.stdout) == ABI.size + (0 if status else VOCAB * 4), "row length")
        return list(header[517:517+n]), np.frombuffer(p.stdout, "<f4", offset=ABI.size)

    for prompt in [PROMPT, [4], [1, 5, 19], PROMPT]:
        got, row = call(request(prompt))
        gold, scores = reference(prompt, LIMIT)
        require(got == gold and np.allclose(row, scores, rtol=0, atol=2e-6), "decode mismatch")
        print("verified", prompt, got, "peak", float(abs(row - scores).max()))
    eos = reference(PROMPT, 1)[0][0]
    require(call(request(PROMPT, eos=eos))[0] == [eos], "EOS")
    for msg, code in [(request([VOCAB]), 2), (request(PROMPT, 65), 1),
                      (request([1] * CAPACITY), 1)]:
        require(not call(msg, code)[0], "invalid request accepted")


def build(dst, arm):
    pkg = dst / "fixture"
    args = generate(pkg)
    data = pkg / "data.bin"
    if arm:
        link(pkg, data, *args)
        return [pkg/"launch", pkg/"guest.bin", data], pkg/"guest.bin"
    fields = arena_layout(data, *args)
    (pkg/"layout.h").write_text("".join(f"constexpr size_t {k}={v};\n" for k,v in fields.items()))
    files = {name: digest(pkg/name) for name in ("layout.h", "data.bin")}
    (pkg/"guest.json").write_text(json.dumps(dict(version=2, files=files, vocab=VOCAB,
                                                  program=digest(pkg/"program.inc"))))
    req = dst/"demo.req"
    req.write_bytes(request(PROMPT))
    image = dst/"uefi"
    subprocess.run([BM/"image.sh", pkg, req, image, BM/"targets/q35.toml"],
                   env=dict(os.environ, QEMU_TEST="1"), check=True)
    return [image/"host", data], image/"engine.o"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qemu", action="store_true", help="Also boot the Linux-built UEFI image under TCG")
    args = parser.parse_args()
    system = (platform.system(), platform.machine())
    arm = system == ("Darwin", "arm64")
    require(arm or system == ("Linux", "x86_64"), "Apple silicon or x86-64 Linux required")
    require(not (arm and args.qemu), "--qemu requires x86-64 Linux")
    with tempfile.TemporaryDirectory() as tmp:
        roots = [Path(tmp)/s for s in ("first", "second")]
        hashes = []
        for dst in roots:
            dst.mkdir()
            cmd, binary = build(dst, arm)
            verify(cmd)
            hashes.append([digest(p) for p in (dst/"fixture/program.inc", dst/"fixture/data.bin", binary)])
        require(hashes[0] == hashes[1], "non-reproducible guest or fixture")
        print("PASS two independent builds", binary.name, hashes[0], flush=True)
        if args.qemu:
            dst = roots[1]
            subprocess.run([sys.executable, "-B", BM/"boot_test.py", dst/"uefi",
                            dst/"fixture", dst/"demo.req", "--cpu", "qemu64"], check=True)


if __name__ == "__main__":
    main()
