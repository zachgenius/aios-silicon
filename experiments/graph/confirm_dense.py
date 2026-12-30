"""E279. Hold out different inputs and rebuild through the public compiler CLI."""
import sys
from test_dense import (CAP,CASES,Path,check,reference,fingerprint,validate,verify_source,run,
                        compare,pack,subprocess,tempfile,np,import_graph)
from dense_bench import panel


EXPECTED={"encoder":set(),"image":{8},"decoder":{32}}


def holdout(name):
    if name=="encoder":
        rng=np.random.default_rng(279)
        return [dict(input_ids=rng.integers(1,1124,(1,97),dtype=np.int64)) for _ in range(3)]
    if name=="image":
        y,x=np.indices((224,224))
        ramp=(x-112)/112.
        blocks=((x//16+y//16)%2)*2-1.
        examples=[np.stack((ramp,ramp.T,-ramp)),np.stack((blocks,blocks,blocks)),
                  np.random.default_rng(279).normal(size=(3,224,224))]
        return [dict(pixel_values=v[None].astype("<f4")) for v in examples]
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
    prefix=tok.encode("Answer the final question using one word. "*16).ids
    rows=[]
    for place in ("Canada","Germany","Spain"):
        ids=tok.encode("The capital of "+place+" is").ids
        rows.append(dict(input_ids=np.array([(prefix+ids)[-64:]],dtype="<i8")))
    return rows


def confirm(name):
    source,task=CASES[name]
    samples=holdout(name)
    verify_source(source)
    base=Path(tempfile.mkdtemp(dir=CAP,prefix="confirm-"+name+"-")).resolve()
    print("holdout",name,base)
    sample=base/"example.npz"
    np.savez(sample,**samples[0])
    def cli(opt):
        subprocess.run([sys.executable,"-B","-u",Path(__file__).with_name("compiler.py"),source,
                        sample,base/opt,"--opt",opt,"--archive"],check=True,timeout=240)
    for opt in ("indexed","dense"):cli(opt)
    g,model=import_graph(source,samples[0],task)
    refs=reference(model,source,samples)
    data=[pack(g,s) for s in samples]
    payload=b"".join(data+[data[0]])
    print("holdout fixture",fingerprint(payload))
    for opt in ("indexed","dense"):
        root=base/opt
        meta=validate(root)
        check(data[0]==(root/"sample.bin").read_bytes(),"CLI input")
        if opt=="dense":
            choices={r["tile"] for r in meta["dense"]}
            print("schedule",name,"matrix count",len(meta["dense"]),"tiles",sorted(choices))
            check(choices==EXPECTED[name],"schedule regression")
            check((root/"memory.json").read_bytes()==(base/"indexed"/"memory.json").read_bytes(),"layout")
        compare(g,refs,run(root,payload),"gpu",name!="encoder")
    del g,model,refs
    print("PASS public CLI and fresh inputs",name)
    panel(name,base=base,samples=samples,rounds=12)


if __name__=="__main__":
    for name in ("encoder","image","decoder"):confirm(name)
