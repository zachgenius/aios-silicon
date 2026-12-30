"""E136. Every linear and matmul in an original small encoder, across requests."""
from collections import Counter
from pathlib import Path
import subprocess
import numpy as np
from backend import execute,verify_source,check,pack
from compiler import import_graph
from test_graph import examples,reference


def test():
    source=Path("models/graphs/text")
    for name in ("config.json","model.safetensors"):
        verify_source(source/name)
    samples=examples("encoder")
    print("input IDs",[s["input_ids"].tolist() for s in samples])
    g,model=import_graph(source,samples[0],"auto")
    counts=Counter(op for op,*_ in g.calls)
    print("operations",dict(sorted(counts.items())))
    check(counts["matmul"]==10 and counts["linear"]>=30,"matrix coverage")
    refs=reference(model,source,samples)
    for tensors in refs:
        for v,t in zip(g.outputs.values(),tensors,strict=True):
            check(t.shape==v.shape and v.dtype==str(t.dtype)=="float32","output ABI")
    exe,y=execute(g,samples)
    target=np.stack([np.concatenate([a.ravel() for a in tensors]) for tensors in refs])
    for i,(row,ref) in enumerate(zip(y,target,strict=True)):
        delta=row.astype("f8")-ref
        err=np.abs(delta).max()
        rel=np.linalg.norm(delta)/np.linalg.norm(ref)
        print("sample",i,"values",row.size,"max_abs",float(err),"relative_l2",float(rel))
        check(err<1e-4 and rel<1e-4,"encoder drift")
    invalid=bytearray(pack(g,samples[0]))
    invalid[:8]=(1<<40).to_bytes(8,"little")
    bad=subprocess.run([exe],input=invalid,capture_output=True,timeout=30)
    check(bad.returncode==1 and not bad.stdout and b"index outside tensor" in bad.stderr,"invalid ID")
    print("PASS complete encoder vs source, A/B/A, truncated input, invalid ID")


if __name__=="__main__":
    test()
