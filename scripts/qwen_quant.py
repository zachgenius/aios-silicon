"""Review E29 compile, numerical and standalone records without loading a model."""
import csv
import math
from pathlib import Path
import sys
from qwen import check, FIXTURES, SHA

IMAGES = {
    8: (670613504, "47825b20fa2dbb1d5644545dcd844c73efe3c453219b5f20b874430b7cdba21d"),
    4: (372621312, "f43b5badb09ee0c75138f35e5531f7d9ae6f6f5f94d6848a312f38431d453b63"),
}
# Freeze the measured trajectories independently from the same-prefix BF16 check.
OUTPUT = {
    (8,"raw"): (FIXTURES["raw"][2][:4], " Paris. The capital"),
    (8,"chat"): (FIXTURES["chat"][2], "2 + 2 = 4  \nAnswer: 4"),
    (4,"raw"): ([220,16,15,15], " 100"),
    (4,"chat"): ([17,488,220,17,284,220,19,13,2303,16141,25,220,19,13,151645], "2 + 2 = 4.  \nAnswer: 4."),
}


def trace(path):
    lines=Path(path).read_text().splitlines()
    check(lines.count("Clean working tree")==1 and lines[-1:]==["Suite exit=0"] and
          sum(s.startswith("Source ") for s in lines)==1,"incomplete or dirty trace")
    check(not any(s.startswith(("qtime,","qpair,","gate_request,","proj_request,","sensor,"))
                  for s in lines),"unexpected benchmark")
    return lines


def single(lines,prefix):
    found=[s for s in lines if s.startswith(prefix)]
    check(len(found)==1,f"missing or duplicate {prefix}")
    return found[0]


def compile_check(lines,bits):
    size,digest=IMAGES[bits]
    check(size==18624512*(4+4*bits)+131072,"format size")
    row=single(lines,f"E29 compiled bits={bits} ")
    check(row.startswith(f"E29 compiled bits={bits} tensors=310 blocks=18624512 bytes={size} matrix_rel=")
          and row.endswith("sha256="+digest),"compiler mismatch")
    rel=float(row.split("matrix_rel=")[1].split()[0])
    check(math.isclose(rel,{8:0.00543796422,4:0.0985812645}[bits],rel_tol=1e-5),"weight drift")
    check(lines.count(f"E29 layout bits={bits} matrices=197 norms=113 groups_checked=1773 "
                      f"edges=pass bytes={size} sha256={digest}")==1,"layout or reference mismatch")
    print(f"Q{bits} bytes={size} saved={100*(1-size/1192099840):.2f}% weight_rel={rel:.6g}")


def review(compiler,native,artifacts):
    check("model.safetensors: OK" in compiler and "tokenizer.json: OK" in compiler,"source checksum")
    check(any("E20 compiled tensors=311" in s and SHA in s for s in artifacts)
          and "E29 BF16 original image and one-submit greedy control passed" in artifacts
          and "E20 PASS seven malformed checkpoint controls" in artifacts,"BF16 regression")
    decisions=list(csv.reader(s for s in native if s.startswith("decision,")))
    check(len(decisions)==sum(len(ids) for ids,_ in OUTPUT.values()) and
          sum(s.startswith("quant,") for s in native)==4,"wrong decision count")
    for bits,(size,digest) in IMAGES.items():
        compile_check(compiler,bits)
        archive=single(native,f"E29 archive bits={bits} kernels=13 direct=8 indirect=9 device=")
        device=archive.split("device=")[1]
        check(native.count(f"E29 engine bits={bits} device={device} direct=8 indirect=9 "
                           f"stride={32*(4+4*bits)} bytes={size} sha256={digest}")==1,
              "wrong archive, stride or payload")
        check(native.count(f"E29 PASS bits={bits} admission=8 boundaries=2 immediate_eos=2 isolation=1")==1,
              "missing limits")
        check(artifacts.count(f"E29 standalone bits={bits} modes=3 negative=7 token_hex="+
                              ("2050617269730a" if bits==8 else "200a"))==1,"standalone mismatch")
        for case,limit in (("raw",4),("chat",16)):
            prompt,_,bf16=FIXTURES[case]
            ids,text=OUTPUT[bits,case]
            row=single(native,f"quant,{case},{bits},").split(",")
            _,_,_,p,cap,n,steps,commits,waits,stop,layers,logits,matched,peak,hextext=row
            check(tuple(map(int,(p,cap,n,steps,commits,waits)))==
                  (prompt,limit,len(ids),prompt+len(ids)-1,1,1) and
                  stop==("eos" if ids[-1] in (151643,151645) else "length") and
                  bytes.fromhex(hextext).decode()==text,"work, stop or output drift")
            check(all(0<=float(x)<1e-3 for x in (layers,logits)),"packed kernel drift")
            errors=[]
            same=0
            for i,token in enumerate(ids):
                _,tag,b,index,actual,reference,error=decisions.pop(0)
                ref=int(reference)
                check((tag,int(b),int(index),int(actual))==(case,bits,i,token)
                      and 0<=ref<151669 and 0<=float(error)<math.inf,"decision drift")
                if ids[:i]==bf16[:i]:
                    check(ref==bf16[i],"original checkpoint drift")
                same+=ref==token
                errors.append(float(error))
            check(same==int(matched) and max(errors)==float(peak),"BF16 comparison mismatch")
            print(f"{case} positions={steps} layer_rel={layers} logit_rel={logits} "
                  f"BF16_matches={matched}/{n} max_BF16_rel={peak} output={text!r}")


if __name__=="__main__":
    check(len(sys.argv) in (2,4),"supply one combined trace or compile, check and artifacts records")
    files=[trace(path) for path in sys.argv[1:]]
    review(*(files*3 if len(files)==1 else files))
