"""Validate the original schema and test the deployable Qwen binary outside the repo."""
import json
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
from compile import SOURCE, DEST, unique, validate


def reject(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("malformed checkpoint accepted")


def checkpoint_tests():
    path = SOURCE / "model.safetensors"
    with path.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length), object_pairs_hook=unique)
    size = path.stat().st_size - length - 8
    validate(header, size)
    reject(lambda: json.loads('{"x":1,"x":2}', object_pairs_hook=unique))
    reject(lambda: validate(header, size-2))
    reject(lambda: validate(header, size+2))
    key = "model.embed_tokens.weight"
    for field, value in [("data_offsets", header["lm_head.weight"]["data_offsets"]),
                         ("dtype", "F16"), ("shape", [1024, 151936])]:
        bad = header | {key: header[key] | {field: value}}
        reject(lambda: validate(bad, size))
    del header[key]
    reject(lambda: validate(header, size))
    print("E20 PASS seven malformed checkpoint controls")


def image_tests():
    with TemporaryDirectory(prefix="aios-qwen-") as folder:
        image = Path(folder).resolve()
        for name in ("qwen", "tokenizer.json", "qwen.archive", "qwen.metallib", "LICENSE"):
            shutil.copy2(DEST/name, image/name)
        weights = image/"weights.bf16"
        shutil.copyfile(DEST/weights.name, weights)

        def invoke(*args, error=None):
            result = subprocess.run(["./qwen", *args], cwd=image, capture_output=True,
                                    text=True, timeout=90)
            if error:
                if result.returncode != 1 or error not in result.stderr or result.stdout:
                    raise AssertionError(f"expected rejection {error}: {result.stderr}")
            elif result.returncode or "strict_archive_hits=8" not in result.stderr:
                raise AssertionError(result.stderr)
            else:
                generic = "9 trunk=254 whole=259 gate=generic qkv=generic vocab=generic"
                fixed = "10 trunk=254 whole=259 gate=fixed qkv=generic vocab=generic"
                expected = {"--gate-fixed": fixed, "--e27": fixed,
                            "--gate-fused": "10 trunk=226 whole=231 gate=fused qkv=generic vocab=generic",
                            "--gate-generic": generic, "--sync": generic,
                            "--qkv-pair": "11 trunk=254 whole=259 gate=fixed qkv=pair vocab=generic",
                            "--vocab-pair": "11 trunk=254 whole=259 gate=fixed qkv=generic vocab=pair"}
                default = "--e27" if "gpu=Apple M3 Max " in result.stderr else "--gate-generic"
                program = expected.get(args[0],expected[default])
                if "indirect_archive_hits="+program not in result.stderr:
                    raise AssertionError(result.stderr)
                if args[0]!="--sync" and "mode=autonomous commands=1 waits=1" not in result.stderr:
                    raise AssertionError(result.stderr)
            return result.stdout

        args = ["--raw", "The capital of France is", "4"]
        if len(list(image.iterdir())) != 6 or any(f.is_symlink() for f in image.iterdir()):
            raise AssertionError("deployment must be six local files")
        standalone = invoke(*args)
        cpu = subprocess.check_output([DEST/"qwen", "--cpu", *args], text=True)
        if standalone != cpu or standalone != invoke("--sync", *args) or not standalone.startswith(" Paris"):
            raise AssertionError("standalone and CPU output mismatch")
        print("PASS six copied files, strict Metal archive, one submission and wait, "
              "same text as ARM64 on source checkpoint", repr(standalone))
        for gate in ("--gate-generic","--gate-fixed","--gate-fused"):
            if invoke(gate,*args)!=standalone:
                raise AssertionError(f"{gate} changed generation")
            invoke(gate,"--raw","test","65",error="128 total")
        print("E27 PASS standalone generic, fixed and fused archive, selection, output and cap")
        for option in ("--e27","--qkv-pair","--vocab-pair"):
            if invoke(option,*args)!=standalone:
                raise AssertionError(f"{option} changed standalone generation")
            invoke(option,"--raw","test","65",error="128 total")
        invoke("--qkv-pair","--vocab-pair",*args,error="usage:")
        print("E28 PASS standalone E27, QKV only, vocabulary only, cap and conflicting modes")
        invoke("--raw", "test", "65", error="128 total")
        invoke("--chat", "<|im_start|>", error="reserved token")
        saved = image/"intact.bf16"
        weights.rename(saved)
        weights.write_bytes(b"truncated")
        invoke(*args, error="invalid image length")
        saved.replace(weights)
        (image/"qwen.archive").write_bytes(b"invalid")
        invoke(*args, error="cannot load Qwen binary archive")
        with (image/"tokenizer.json").open("r+b") as f:
            f.write(b"!")
        invoke(*args, error="SHA256 mismatch")
        print("E20 PASS standalone archive equals CPU, caps, reserved token and three damaged artifacts")


if __name__ == "__main__":
    checkpoint_tests()
    image_tests()
