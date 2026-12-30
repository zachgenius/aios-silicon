"""Relink the checked Qwen3 short plan for four isolated subproblems."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from matching import cases, require
from reason import digest, encode, serial, verify, worker

HERE = Path(__file__).resolve().parent
ISA = HERE.parent / "isa"
COMPACT = {
    "binding.inc": "95349262d9b7899f92701fbe009424e253408fa59f432318bb8b0ed090c25536",
    "graph.inc": "d07e3153f105578459bf59cf835d3a1613e87f602bd6c1c95320d13b0f2a3e25",
    "prefill.inc": "4f2c9b2cf5c02efd7dc080b3edc1867edab6a9053d6619d76bd431196d162d98",
    "short.inc": "86eb7a6c32877c6443a39e3da741d168ab018b0195e55733edcbfc74f0fb1b2a",
}
HEADERS = {
    "binding.inc": "e0def78dc3e398c8383d47bc6525a32a4bf4376ca0eca70240283633bc8f6b26",
    "graph.inc": "6fbe5fc72b64cc493b2e8651ce5b2e5c14856de397358da98272a795c55ba272",
    "prefill.inc": "afc4bbc89edd890643a67b0908ee492edda352ef6080714a865bb31fdb6d26e6",
    "short.inc": "4f2c9b2cf5c02efd7dc080b3edc1867edab6a9053d6619d76bd431196d162d98",
}


def build(root, compiler, tmp, compact=False, *, exits=False):
    sys.path.insert(0, str(ISA))
    from causal_pack import compile_one, save
    headers = COMPACT if compact else HEADERS
    if compact:
        require(digest(compiler / "data.bin") == digest(root / "data.bin"), "weights changed")
        root = compiler
        meta = json.loads((root / "manifest.json").read_text())
        archives = meta["binding"]["archives"].copy()
        for label, part in (("op", meta), ("prefill", meta["prefill"]), ("short", meta["binding"]["short"])):
            archives.update({label + str(i): sha for i, sha in enumerate(part["archives"])})
        for name, sha in archives.items():
            path = root / (name + ".archive")
            require(digest(path) == sha and (root / (name + ".metallib")).read_bytes() in path.read_bytes(),
                    "archive mismatch " + name)
    for name, sha in headers.items():
        require(digest(compiler / name) == sha, name)
    for path in root.iterdir():
        if path.stem != "many" and (path.suffix in (".archive", ".metallib") or path.name == "data.bin"):
            os.symlink(path, tmp / path.name)
    width = 16 if compact else 64
    source = f"#define R 1\n#define B 2\n#define SPLIT 1\n#define EXP2 1\n#define ISOLATED_ROWS {width}\n"
    save(tmp, "many", compile_one(source + (ISA / "attention.metal").read_text()))
    exe = tmp / "panel"
    subprocess.run(["xcrun", "clang++", "-std=c++20", "-O2", "-fobjc-arc", "-ffp-contract=off",
                    "-Wl,-dead_strip", "-framework", "Foundation", "-framework", "Metal",
                    *(["-DAIOS_RESIDUAL_EXIT"] if exits else []),
                    "-iquote", compiler, HERE / "panel.mm", "-o", exe], check=True)
    print("panel", digest(exe), "segmented attention", digest(tmp / "many.archive"))
    libs = subprocess.check_output(["otool", "-L", exe]).lower()
    require(not any(s in libs for s in (b"torch", b"mlx.", b"llama", b"ggml", b"coreml", b"accelerate")),
            "inference dependency")
    return exe


def pack(prompts, options, pad=0):
    require(len(prompts) == len(options) == 4 and all(0 < len(x) <= 64 for x in prompts), "panel")
    tokens = [j for row in prompts for j in row + [pad] * (64 - len(row))]
    return struct.pack("<264I", *map(len, prompts), *options, *tokens)


def packed(p, prompts, options, pad=0):
    p.stdin.write(pack(prompts, options, pad))
    p.stdin.flush()
    raw = p.stdout.read(64)
    require(len(raw) == 64, "panel response")
    return [list(row) for row in struct.iter_unpack("<4f", raw)]


def audit(root, exe, tokenizer):
    fixtures = [encode(tokenizer, problem) for _, problem, _ in cases("pilot")]
    fixtures.append(([[i + 1 for i in range(n)] for n in (32, 33, 63, 64)], [0, 1, 42, 151935]))
    with worker([root / "window", "scores"]) as ref, worker([exe]) as panel:
        for i, (ids, options) in enumerate(fixtures):
            expected = serial(ref, ids, options)
            got = packed(panel, ids, options)
            error = max(abs(x - y) for a, b in zip(expected, got) for x, y in zip(a, b))
            print(i, "lengths", *map(len, ids), "max_abs", error)
            require(got == expected, "independent score mismatch")
            reverse = packed(panel, ids[::-1], options[::-1], pad=766)
            require(reverse == [row[::-1] for row in got[::-1]], "order or padding")
            altered = packed(panel, [[42] * 64] + ids[1:], options)
            require(altered[1:] == got[1:], "neighbor contamination")
            require(packed(panel, ids, options) == got, "request isolation")
    raw = pack(*fixtures[0])
    for offset, value in ((0, 0), (4, 65), (16, 151936), (32, 151936)):
        corrupt = raw[:offset] + struct.pack("<I", value) + raw[offset+4:]
        r = subprocess.run([exe], input=corrupt, capture_output=True, timeout=30)
        require(r.returncode == 1 and not r.stdout and r.stderr.splitlines()[-1] in
                (b"length", b"option", b"input"), "malformed request")
    print("PASS 144 scores, reordering, padding, neighbor changes, replay and 4 invalid requests")


if __name__ == "__main__":
    image, compiler = map(lambda x: Path(x).resolve(), sys.argv[1:])
    tokenizer = verify(image)
    with TemporaryDirectory(dir="build/capture") as tmp:
        audit(image, build(image, compiler, Path(tmp).resolve()), tokenizer)
