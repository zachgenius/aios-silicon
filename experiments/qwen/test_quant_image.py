"""Small standalone and negative controls for E29 through E32. No benchmark workload."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from compile import DEST, require
from test_image import checkpoint_tests

PROMPT = ("--raw","The capital of France is","1")


def invoke(root,*args,error=None):
    proc = subprocess.run(["./qwen",*args],cwd=root,capture_output=True,timeout=180)
    diagnostic = proc.stderr.decode()
    if error:
        require(proc.returncode==1 and error in diagnostic and not proc.stdout,
                f"expected {error}, got {diagnostic}")
    else:
        require(proc.returncode==0,diagnostic)
        if args[0]=="--raw":
            require("commands=1 waits=1" in diagnostic,"wrong submission count")
    return proc.stdout


def standalone(bits):
    layers = bits in ("layers","sensitivity")
    mixed = bits=="mixed" or layers
    source = DEST.with_name(f"qwen-{bits}" if mixed else f"qwen-q{bits}")
    # Q4 has the right embedding kernel for mask 6 but lacks the second projection.
    other_bits = 4 if mixed else 12-bits
    other = DEST.with_name(f"qwen-q{other_bits}")
    with TemporaryDirectory(dir="build") as folder:
        root = Path(folder)
        for name in ("qwen","tokenizer.json","qwen.archive","qwen.metallib","LICENSE"):
            shutil.copy2(source/name,root/name)
        # Reuse the real weights read-only. No original safetensors or compiler nearby.
        filename = f"weights.{bits}" if layers else "weights.mix" if mixed else f"weights.q{bits}"
        weights = root/filename
        weights.symlink_to((source/weights.name).resolve())
        output = invoke(root,*PROMPT)
        require(output==invoke(root,"--cpu",*PROMPT)==invoke(root,"--sync",*PROMPT),
                "native modes disagree")
        invoke(root,"--raw","test","65",error="128 total")
        invoke(root,"--raw","test","-1",error="unsigned")
        invoke(root,"--chat","<|im_end|>",error="reserved")
        invoke(root,"--benchmark",error="usage:")
        for name in ("qwen.archive","qwen.metallib"):
            shutil.copy2(other/name,root/name)
        invoke(root,*PROMPT,error="missing kernel")
        weights.unlink()
        weights.symlink_to((other/f"weights.q{other_bits}").resolve())
        invoke(root,"--cpu",*PROMPT,error="invalid image length")
        weights.unlink()
        with weights.open("wb") as f:
            f.truncate((source/weights.name).stat().st_size)
        invoke(root,"--cpu",*PROMPT,error="SHA256 mismatch")
        if layers:
            weights.unlink()
            original = DEST.with_name("qwen-mixed")/"weights.mix"
            require(original.stat().st_size==(source/filename).stat().st_size,"wrong equal-size control")
            weights.symlink_to(original.resolve())
            invoke(root,"--cpu",*PROMPT,error="SHA256 mismatch")
            if bits=="sensitivity":
                weights.unlink()
                original = DEST.with_name("qwen-layers")/"weights.layers"
                require(original.stat().st_size==(source/filename).stat().st_size,"wrong E31 size")
                weights.symlink_to(original.resolve())
                invoke(root,"--cpu",*PROMPT,error="SHA256 mismatch")
                print(f"E32 standalone layers=28 modes=3 negative=9 rejected_e30=1 rejected_e31=1 token_hex={output.hex()}")
                return
            print(f"E31 standalone layers=28 modes=3 negative=8 rejected_e30=1 token_hex={output.hex()}")
            return
        label = "E30 standalone mask=6" if mixed else f"E29 standalone bits={bits}"
        print(f"{label} modes=3 negative=7 token_hex={output.hex()}")


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--sensitivity"]:
        standalone("sensitivity")
        sys.exit(0)
    if sys.argv[1:]==["--layers"]:
        standalone("layers")
        sys.exit(0)
    if sys.argv[1:]==["--mixed"]:
        standalone("mixed")
        sys.exit(0)
    require(not sys.argv[1:],"unknown artifact test")
    checkpoint_tests()
    require(invoke(DEST,*PROMPT)==b" Paris\n","BF16 regression")
    print("E29 BF16 original image and one-submit greedy control passed")
    for bits in (8,4):
        standalone(bits)
