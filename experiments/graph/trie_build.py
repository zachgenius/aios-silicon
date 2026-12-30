"""Specialize aligned dense grids from the accepted image and relink its attention boundary."""
import json
import re
from pathlib import Path
import subprocess
import sys

from panel import HEADERS, HERE, ISA
from reason import digest
from matching import require


def repack(root, compiler, dst, products):
    """Permute 16x8 BF16 fragments into the M3 Max lane order offline."""
    import numpy as np

    calls = (compiler/"short.inc").read_text().split("calls[]=")[1]
    offsets = [int(x) for x in re.findall(r"\{\d+,\d+,\d+,\d+,\{\d+,(\d+),",calls)]
    intervals = sorted((offsets[p["call"]],p["cols"],p["k"]) for p in products)
    image = dst/"data.bin"
    order = (0,5,6,2,7,3,1,4)
    inverse = tuple(order.index(i) for i in range(8))
    with (root/"data.bin").open("rb") as src, image.open("xb") as out:
        for offset,n,k in intervals:
            require(src.tell()<=offset and n%16==k%8==0, "overlapping fragment")
            out.write(src.read(offset-src.tell()))
            data = np.frombuffer(src.read(2*n*k),dtype="<u2").reshape(n//16,2,2,2,2,k//8,2,4)
            packed = np.ascontiguousarray(data.transpose(order))
            require(np.array_equal(packed.transpose(inverse),data),"BF16 round trip")
            out.write(packed.tobytes())
        out.write(src.read())
    require(image.stat().st_size==(root/"data.bin").stat().st_size,"image length")
    print("lossless permutation",len(intervals),sum(2*n*k for _,n,k in intervals),"bytes")
    return digest(image)


def build(root, compiler, dst, shape=None, fragments=False, moves=False, activation=False):
    sys.path.insert(0, str(ISA))
    from causal_pack import compile_one, save
    for name, sha in HEADERS.items():
        require(digest(compiler/name) == sha, name)
    plan = json.loads((root/"manifest.json").read_text())["binding"]["short"]
    grids = [0]*(1+max(x[1] for x in plan["ops"]))
    for p in plan["dense"]:
        require(p["rows"] == 256 and p["tile"] == 32 and not p["scalar_outputs"] and
                not p["inner_tail"] and p["storage"] == "bf16" and
                p["threads"] == 256*p["cols"]//32, "matrix geometry")
        grids[p["call"]] = p["threads"]
    require(sum(bool(g) for g in grids)==196, "matrix coverage")
    replacements = set()
    scale = 1
    if shape:
        from dense_codegen import shader
        r,c = shape
        scale = 4//(r*c)
        calls = (compiler/"short.inc").read_text().split("calls[]=")[1]
        kernels = [int(x) for x in re.findall(r"\{(\d+),\d+,\d+,\d+,\{", calls)]
        mapping = {}
        for p in plan["dense"]:
            key = p["cols"],p["k"]
            index = kernels[p["call"]]
            require(mapping.setdefault(key,index)==index, "inconsistent matrix kernel")
        require(len(set(mapping.values()))==len(mapping), "overlapping matrix kernels")
        for (n,k), kernel in mapping.items():
            name = "short"+str(kernel)
            replacements.add(name)
            code = shader("" if activation else "A" if fragments else "AW",r,c,shape=(n,k))
            # Static shape. Eliminate the unused parameter binding in this ABI.
            code = code.replace("constant Params& z,","").replace("a,b,o,z,i","a,b,o,i")
            save(dst,name,compile_one(code))
    (dst/"dense_rows.inc").write_text(f"constexpr unsigned tileScale={scale};\n"+
                                      "constexpr unsigned denseRows[]={" +
                                      ",".join(map(str,grids)) + "};\n")
    if activation:
        require(moves and fragments,"activation requires packed weights")
        depths = [0]*len(grids)
        for p in plan["dense"]:
            require(p["k"]<=3072, "staging limit")
            depths[p["call"]] = p["k"]
        with (dst/"dense_rows.inc").open("a") as f:
            f.write("constexpr unsigned depths[]={"+",".join(map(str,depths))+"};\n")
        save(dst,"activation",compile_one((HERE/"branch_stage.metal").read_text()))
    if moves:
        require(shape == (1,1), "live row granularity")
        for kernel, heads in ((11,16),(13,8),(14,0),(19,16)):
            name = "short"+str(kernel)
            replacements.add(name)
            code = (f"#define HEADS {heads}\n#define ROTATE {int(kernel==14)}\n"
                    f"#define REVERSE {int(kernel==19)}\n"+(HERE/"branch_move.metal").read_text())
            save(dst,name,compile_one(code))
    stamp = "digest"
    if fragments:
        require(shape is not None,"fragment kernels required")
        stamp = '"'+repack(root,compiler,dst,plan["dense"])+'"'
        print("reordered digest",stamp)
        replacements.add("data")
    (dst/"weight_stamp.inc").write_text("constexpr const char* branchDigest="+stamp+";\n")
    for path in root.iterdir():
        if path.stem not in replacements and path.stem not in ("append","mergeMany","many") and (
                path.suffix in (".archive",".metallib") or path.name == "data.bin"):
            (dst/path.name).symlink_to(path)
    source = (HERE/"branches.metal").read_text()
    save(dst,"append",compile_one("#define EXPAND 1\n"+source))
    save(dst,"mergeMany",compile_one(source))
    prefix = "#define R 1\n#define B 2\n#define SPLIT 1\n#define EXP2 1\n#define BRANCH_STRIDE 1\n"
    save(dst,"many",compile_one(prefix+(ISA/"attention.metal").read_text()))
    exe = dst/"branches"
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-ffp-contract=off",
                    "-Wl,-dead_strip","-framework","Foundation","-framework","Metal","-DAIOS_TRIE",
                    *(["-DAIOS_LIVE_HEADS"] if moves else []),
                    *(["-DAIOS_ACTIVATION"] if activation else []),
                    "-iquote",compiler,"-iquote",dst,HERE/"panel.mm","-o",exe],check=True)
    print("compiled",exe,digest(exe),"grids",digest(dst/"dense_rows.inc"))
    return exe
