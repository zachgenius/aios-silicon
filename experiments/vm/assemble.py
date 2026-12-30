"""Assemble a bounded reasoning program. All sizes are in 32-bit words or counts."""
import argparse
import hashlib
from pathlib import Path
import re
import struct

OPS = {}
for line in Path(__file__).with_name("ops.inc").read_text().splitlines():
    name, a, b, c = re.fullmatch(r"OP\((\w+),\s*(.),\s*(.),\s*(.)\)", line).groups()
    OPS[name] = len(OPS), (a+b+c).rstrip("Z")


def number(text, limit=0xffffffff):
    if not re.fullmatch("[0-9]+", text) or int(text)>limit:
        raise ValueError(f"expected integer in 0..{limit}, got {text}")
    return int(text)


def assemble(source):
    labels, code = {}, []
    limits = None
    for line_no, line in enumerate(source.splitlines(), 1):
        words = line.partition("#")[0].split()
        if not words:
            continue
        name, *args = words
        if limits is None:
            if name != ".limits" or len(args) != 5:
                raise ValueError("first directive must be .limits inputs steps depth outputs prompts")
            limits = [number(s, cap) for s, cap in zip(args, (32,4096,8,64,2))]
            if not limits[1]:
                raise ValueError("steps must be positive")
        elif name.endswith(":"):
            key = name[:-1]
            if args or key in labels or not re.fullmatch(r"[a-zA-Z_]\w*", key):
                raise ValueError(f"line {line_no} invalid or duplicate label")
            labels[key] = len(code)
        else:
            code.append((line_no, name, args))
    if not 1 <= len(code) <= 256 or any(v >= len(code) for v in labels.values()):
        raise ValueError("need 1..256 instructions and no dangling label")
    words = [0x314d5652, 1, len(code), *limits]
    for line_no, name, args in code:
        try:
            op, schema = OPS[name]
            if len(schema) != len(args):
                raise ValueError("wrong operand count")
            values = [0]*3
            for i, (kind, text) in enumerate(zip(schema, args)):
                if kind in "RQ":
                    if not text.startswith("r"):
                        raise ValueError("expected register")
                    value = number(text[1:], 28 if kind=="Q" else 31)
                elif kind == "L":
                    value = labels[text]
                elif kind == "P":
                    value = number(text, limits[4]-1)
                elif kind == "A":
                    value = number(text, limits[0]-4)
                else:
                    value = number(text)
                values[i] = value
            words.extend((op,*values))
        except (KeyError, ValueError) as e:
            raise ValueError(f"line {line_no} {name} error {e}") from e
    body = struct.pack(f"<{len(words)}I", *words)
    return body + hashlib.sha256(body).digest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    try:
        image = assemble(args.source.read_text())
        args.output.write_bytes(image)
        print(args.source.name, len(image), image[-32:].hex())
    except (ValueError, OSError) as err:
        cli.error(str(err))
