"""Build a disposable q35 test set or check saved VM output on a separate host."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from test_cli import package, call
from runtime_rebuild import ABI, BM, VOCAB, LIMIT, PROMPT, reference, require
from preflight import report

MODES = ("control", "private", "eos")


def prepare(root):
    root.mkdir()
    src = root/"portable"
    package(src)
    ids = ",".join(map(str, PROMPT))
    eos = reference(PROMPT, 1)[0][0]
    for mode in MODES:
        out = root/mode
        extra = [] if mode == "control" else ["--private-map"]
        if mode == "eos":
            extra.extend(["--eos", eos])
        call("compile", src, "-o", out, "--target", "q35", "--bootable",
             "--ids", ids, "--tokens", LIMIT, *extra)
        call("inspect", out)
        response = subprocess.check_output([out/"vm/host", out/"data.bin"],
                                           input=(out/"request.bin").read_bytes(), timeout=30)
        (root/(mode+".ref")).write_bytes(response)
    require((root/"control.ref").read_bytes() == (root/"private.ref").read_bytes(),
            "control and private native programs differ")
    subprocess.run([BM/"image.sh", "--probe", root/"probe"], check=True,
                   env=dict(os.environ, QEMU_TEST="1", AIOS_PRIVATE_MAP="1"))


def review(root, repeats=1):
    for i in range(repeats):
        meta = report(root/f"probe-{i}.uart")
        require(meta["private_map"] and not meta["physical_boot_enabled"], "probe handoff")
        print("probe", i, meta["private_map"], meta["isa"])
        for mode in MODES:
            raw = (root/f"{mode}-{i}.uart").read_bytes()
            require(raw.count(b"AIOS LOADER") == 1, "missing or repeated boot")
            frame = raw[raw.index(b"AIOS LOADER"):]
            match = re.match(rb"AIOS LOADER\r\nAIOS EXIT_OK\r\nAIOS CPU sse2[ a-z0-9]*\r\n"
                             rb"(AIOS PRIVATE [1-9]\d* [1-9]\d*\r\n(?:AIOS RECOVERED UD 6\r\n)?)?AIOS INFER\r\n"
                             rb"AIOS IDS([ 0-9]+)\r\nAIOS ROW (\d+)\r\n", frame)
            require(match and bool(match[1]) == (mode != "control"), "handoff mode")
            expected = (root/(mode+".ref")).read_bytes()
            h = ABI.unpack_from(expected)
            ids = list(map(int, match[2].split()))
            gold = reference(PROMPT, 1 if mode=="eos" else LIMIT)[0]
            require(h[4] == 0 and ids == gold == list(h[517:517+h[3]]), "greedy IDs or EOS")
            row = expected[ABI.size:]
            require(int(match[3]) == len(row) == 4*VOCAB and
                    frame[match.end():] == row+b"\r\nAIOS DONE\r\n", "score bytes")
            print("PASS", mode, i, ids, len(row), "bytes")


def exercise(root):
    prepare(root)
    for mode in ("probe", *MODES):
        probe = mode == "probe"
        image = root/mode if probe else root/mode/"vm"
        args = ["--probe"] if probe else [root/mode, root/mode/"request.bin"]
        cmd = [sys.executable, "-B", BM/"boot_test.py", image, *args]
        subprocess.run(cmd, check=True)
        (image/"qemu64.uart").rename(root/f"{mode}-0.uart")
        if probe:
            subprocess.run([*cmd, "--without-nx"], check=True)
    review(root)
    bad = root/"private-0.uart"
    good = bad.read_bytes()
    for corrupt in (good[:-1], good.replace(b"AIOS PRIVATE", b"OLD"), good+good,
                    good.replace(b"AIOS ROW 128", b"AIOS ROW 127")):
        bad.write_bytes(corrupt)
        try:
            review(root)
        except ValueError:
            continue
        raise AssertionError("accepted corrupted handoff")
    print("PASS bad transcripts refused")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path, help="generate synthetic test files on Linux")
    action.add_argument("--review", type=Path, help="check saved UART logs and matching Linux references")
    action.add_argument("--qemu", action="store_true", help="exercise all paths in local QEMU TCG")
    cli.add_argument("--repeats", type=int, default=1)
    args = cli.parse_args()
    if not 1 <= args.repeats <= 32:
        cli.error("expected 1..32 repeats")
    if args.prepare:
        prepare(args.prepare.resolve())
    elif args.review:
        review(args.review, args.repeats)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            exercise(Path(tmp)/"handoff")
