"""E309–310. Replay the last real decode position with the bound GPU programs."""
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from pair_time import digest, snapshot, unpack, prompt, record
from pair_build import replace, here
from wide_check import cache, image, invoke
from ir import check


def build(src, dest):
    for p in src.iterdir():
        if p.suffix in (".archive", ".metallib", ".inc", ".bin"):
            (dest/p.name).symlink_to(p.resolve())
    text = '#include <random>\n' + (here/"bound.mm").read_text()
    text = replace(text, "    void encode(", '#include "replay_cost.hpp"\n    void encode(')
    text = replace(text, "                set(0,data,seq[2].off[0]);", """
                if(!block && n==span){
                    check(captured.size()<layers,"capture overflow");
                    set(0,data,seq[2].off[0]);set(4,queries,captured.size()*rowBytes);
                    launch(copyRow,heads*dim);
                    captured.push_back(a);
                }
                set(0,data,seq[2].off[0]);""")
    text = replace(text, "else launch(mergeOne,heads*32*32);", """else launch(mergeOne,heads*32*32);
                    if(!block && n==span){
                        size_t index=captured.size()-1;
                        set(0,data,seq[4].off[4]);set(4,reference,index*rowBytes);
                        launch(copyRow,heads*dim);
                        set(0,scratch);set(4,segments,index*stride());
                        launch(copyRow,stride()/4);
                    }""")
    text = replace(text, "worker->run(ids,k,eos,mode);", """check(jobs==1 && k==32 && n%tile==0,"probe fixture");
            worker->prepareProbe();
            worker->run(ids,k,eos,mode);
            if(mode=="generate")worker->probe();""")
    source = dest/"probe.mm"
    source.write_text(text)
    subprocess.run(["xcrun", "clang++", "-std=c++20", "-O2", "-fobjc-arc", "-ffp-contract=off",
                    "-Wl,-dead_strip", "-framework", "Foundation", "-framework", "Metal",
                    "-iquote", dest, "-iquote", here, source, "-o", dest/"window"], check=True, timeout=120)


def measure(src, path, n):
    ids = prompt(n)
    data = record(ids, 32)
    ref, _ = invoke(src, "scores", data)
    scores, _ = invoke(path, "scores", data)
    check(ref == scores and len(ref) == 32*151936*4, "capture logits")
    logits = np.frombuffer(ref, dtype="<f4").reshape(32, -1)
    check(np.isfinite(logits).all(), "finite logits")
    size = (n+31)*28*2*8*128*4
    state = cache(src, data, size)
    check(cache(path, data, size) == state, "capture state")
    print("exact", n, "fixture", digest(data), "scores", digest(ref), "KV", size, state)
    out, _ = invoke(path, "generate", data)
    line, *samples = out.decode().splitlines()
    tokens, times = unpack(line, ids, 32)
    check(tokens == logits.argmax(axis=1).tolist() and times[0] == n//512+1, "greedy or submissions")
    check(samples[-1].startswith("PASS captured") and len(samples) == 2+13*14, "replay count")
    print("greedy", n, *tokens)
    for row in samples:
        print(row)


if __name__ == "__main__":
    snapshot()
    src, _ = image("wide")
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        path = Path(tmp).resolve()
        build(src, path)
        print("probe", digest((path/"window").read_bytes()))
        for n in (512, 2048, 4096):
            measure(src, path, n)
    snapshot()
