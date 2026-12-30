"""Linux-only A/B on the trusted E600 Qwen3 four-row package. No installed kernel changes."""
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

from check_source_capture import metadata, request_abi, require

ROOT=Path(__file__).resolve().parents[1]

# Keep the two eight-lane accumulation chains and horizontal sum identical.
ASM=r"""
    static_assert(!fp16);
    __m256 a,b;
    uint i=0;
    asm volatile(
        "vxorps %[a],%[a],%[a]\n\tvxorps %[b],%[b],%[b]\n\t"
        "1: vpmovzxwd (%[w]),%%ymm2\n\tvpmovzxwd 16(%[w]),%%ymm3\n\t"
        "vpslld $16,%%ymm2,%%ymm2\n\tvpslld $16,%%ymm3,%%ymm3\n\t"
        "vfmadd231ps (%[x]),%%ymm2,%[a]\n\tvfmadd231ps 32(%[x]),%%ymm3,%[b]\n\t"
        "add $32,%[w]\n\tadd $64,%[x]\n\tadd $16,%[i]\n\t"
        "cmp %[n],%[i]\n\tjb 1b"
        :[a]"=&x"(a),[b]"=&x"(b),[w]"+&r"(w),[x]"+&r"(x),[i]"+&r"(i)
        :[n]"i"(N):"ymm2","ymm3","cc","memory");
"""


def build(work,pkg,variant):
    bm=work/"baremetal"
    fs=work/"freestanding"
    bm.mkdir(parents=True)
    fs.mkdir()
    for path in ("baremetal/native.sh","baremetal/x86.hpp","baremetal/team.hpp",
                 "baremetal/host.cpp","baremetal/tile.hpp","freestanding/guest.cpp","freestanding/request.h"):
        shutil.copy2(ROOT/"experiments"/path,work/path)
    for name in ("layout.h","guest.json","program.inc"):
        shutil.copyfile(pkg/name,work/name)
    if variant=="asm":
        header=bm/"x86.hpp"
        text=header.read_text()
        header.write_text(text[:text.index("    __m256 a=")]+ASM+text[text.index("    auto pair="):])
    if variant=="profile":
        path=work/"program.inc"
        code=path.read_text()
        names=set(re.findall(r"^static .*?void (fn\d+)\(.*?parallel_rows<",code,re.M))
        require(names,"no projections")
        def tap(m):
            return ("    {auto start=__rdtsc();"+m[0]+"linear_ticks+=__rdtsc()-start;}"
                    if m[1] in names else m[0])
        path.write_text('unsigned long long linear_ticks;\n'+re.sub(r"^    (fn\d+)\(.*?;",tap,code,flags=re.M))
        path=bm/"host.cpp"
        path.write_text(path.read_text().replace("        infer(r,arena);",r"""
        extern unsigned long long linear_ticks;
        linear_ticks=0;
        auto begin=__builtin_ia32_rdtsc();
        infer(r,arena);
        auto elapsed=__builtin_ia32_rdtsc()-begin;
        std::fprintf(stderr,"share %.8f\n",double(linear_ticks)/elapsed);"""))
    subprocess.run([bm/"native.sh",work,work/"native","avx2"],check=True)
    return work/"native/host"


def run(pkg,tmp):
    meta=metadata(pkg)
    cfg=json.loads((ROOT/"results/2026-12-28-e596-602.json").read_text())
    require(meta["source"]["model.safetensors"]==cfg["safetensors"] and meta.get("prompt_tile")==4
            and meta.get("parallel_rows") and meta["capacity"]==128,"unexpected benchmark package")
    abi=request_abi(meta)
    threads=int(os.environ["AIOS_THREADS"])
    def request(ids):
        return abi.pack(len(ids),8,0xffffffff,0,0,*ids,*([0]*(abi.size//4-5-len(ids))))
    programs={key:build(tmp/key,pkg,key) for key in ("profile","intrinsics","asm")}
    def measure(key,prompts):
        data=b"".join(map(request,prompts))
        result=subprocess.run([programs[key],pkg/"data.bin"],input=data,capture_output=True,check=True,timeout=180)
        stride=abi.size+meta["vocab"]*4
        require(len(result.stdout)==stride*len(prompts),"response size")
        for start in range(0,len(result.stdout),stride):
            require(abi.unpack_from(result.stdout,start)[3:5]==(8,0),"request status")
        times=result.stderr.decode().splitlines()
        return result.stdout,[int(x) for x in times if x.isdigit()],[float(x.split()[1]) for x in times if x.startswith("share ")]
    # One ID avoids the prefill tile during projection attribution.
    profile=measure("profile",[[785]]*5)[2]
    require(len(profile)==5,"projection instrumentation")
    cases=cfg["inputs"]
    base=None
    results={"intrinsics":[],"asm":[]}
    for key in ("intrinsics","asm","asm","intrinsics")*2:
        raw,times,_=measure(key,cases*3)
        if base is None:
            base=raw
            for i,gold in enumerate(cfg["repeat_four"]["ids"]):
                header=abi.unpack_from(raw,i*(abi.size+meta["vocab"]*4))
                require(list(header[-64:-56])==gold,"wrong Qwen3 trajectory")
        require(raw==base and len(times)==9,"changed score bytes or missing timing")
        results[key].extend([sum(times[3:6]),sum(times[6:9])])
    print(json.dumps(dict(threads=threads,linear_fraction=statistics.median(profile[1:]),panel_us=results,
                          median_us={k:statistics.median(v) for k,v in results.items()},exact=True)))


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(sys.argv[1]).resolve(),Path(tmp))
