"""E30 mask 6. Compare every byte to the pinned E29 controls, including norms."""
from contextlib import ExitStack
import hashlib
import json
import math
import mmap
from pathlib import Path
import subprocess
import sys

from compile import HASHES, require, schema, unique

ROOT = Path("build/qwen-mixed")
DIGESTS = {
    4: "f43b5badb09ee0c75138f35e5531f7d9ae6f6f5f94d6848a312f38431d453b63",
    8: "47825b20fa2dbb1d5644545dcd844c73efe3c453219b5f20b874430b7cdba21d",
}


def check():
    for args in (["--mix","0"],["--mix","31"],["--mix","-1"],["--mix","6","--bits","8"]):
        result = subprocess.run([sys.executable,str(Path(__file__).with_name("compile.py")),*args],
                                capture_output=True)
        require(result.returncode==2 and b"--mix" in result.stderr,"invalid options accepted")
    with ExitStack() as stack:
        def load(root,filename):
            manifest = json.loads((root/"manifest.json").read_text(),object_pairs_hook=unique)
            stream = stack.enter_context((root/filename).open("rb"))
            data = stack.enter_context(mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ))
            require(hashlib.sha256(data).hexdigest()==manifest["sha256"] and
                    manifest["source"]==HASHES["model.safetensors"],"image provenance")
            require(manifest["group"]==32 and manifest["scale"]=="F32LE" and
                    manifest["alias"]=={"lm_head.weight":"model.embed_tokens.weight"} and
                    set(manifest["tensors"])==set(schema())-{"lm_head.weight"},"manifest")
            return manifest,data

        m,image = load(ROOT,"weights.mix")
        require((m["format"],m["bits"],m["mask"])==("aios-mixed-v1","mixed",6),"wrong policy")
        controls = {}
        for bits,digest in DIGESTS.items():
            meta,raw = load(Path(f"build/qwen-q{bits}"),f"weights.q{bits}")
            require(meta["sha256"]==digest and meta["bits"]==bits,"wrong control")
            controls[bits] = meta["tensors"],raw
        pos = high = 0
        counts = {4:0,8:0,16:0}
        shapes = schema()
        for key,item in m["tensors"].items():
            shape = shapes[key]
            # Independent specification of the frozen choice.
            bits = 16 if len(shape)==1 else 8 if ".self_attn." in key else 4
            n = math.prod(shape)
            length = 2*n if bits==16 else n//32*(4+4*bits)
            require(pos%256==0 and item==dict(offset=pos,bytes=length,bits=bits,shape=shape),key)
            for b in ((4,8) if bits==16 else (bits,)):
                tensors,data = controls[b]
                off = tensors[key]["offset"]
                require(tensors[key]["bytes"]==length and tensors[key]["bits"]==bits,key)
                for j in range(0,length,1<<20):
                    end = min(j+(1<<20),length)
                    require(image[pos+j:pos+end]==data[off+j:off+end],f"byte mismatch {key}")
            pos += length
            counts[bits] += 1
            if bits==8:
                high += n
        require(pos==len(image)==m["layout"]["bytes"]==460701696 and high==176160768 and
                counts=={4:85,8:112,16:113},"storage or family count")
        print(f"E30 layout mask=6 q4=85 q8=112 norms=113 negative=4 checked_bytes={pos} sha256={m['sha256']}")


def controls():
    # One bounded next-ID check for the pre-existing build targets.
    from test_quant_image import DEST, PROMPT, checkpoint_tests, invoke
    checkpoint_tests()
    for bits in (16,8,4):
        root = DEST if bits==16 else DEST.with_name(f"qwen-q{bits}")
        expected = b" Paris\n" if bits!=4 else b" \n"
        require(invoke(root,*PROMPT)==expected,"autonomous regression")
        if bits!=16:
            require(invoke(root,"--cpu",*PROMPT)==expected,"packed CPU regression")
        print(f"E30 control bits={bits} commands=1 waits=1 token_hex={expected.hex()}")


if __name__=="__main__":
    if sys.argv[1:]==["--controls"]:
        controls()
    else:
        require(not sys.argv[1:],"unknown mixed test")
        check()
