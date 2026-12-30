"""E219. Fuse same-input BF16 projections and their gated activation on a linked decode row."""
import json
from proposal import (BASE,FLAGS,ENV,Path,require,tempfile,subprocess,snapshot,record,
                      request,unpack,np,digest,prompt)
from straight import linked
from causal_pack import compile_one,save

SOURCE="""#include <metal_stdlib>
using namespace metal;
kernel void probe(device const float4* x [[buffer(0)]],device const ushort4* gate [[buffer(1)]],
                  device const ushort4* up [[buffer(2)]],device float* y [[buffer(4)]],
                  uint i [[thread_position_in_grid]]){
    uint row=i/32,lane=i%32;
    float4 g=0,u=0;
    for(uint j=lane;j<256;j+=32){
        uint offset=row*256+j;
        g=fma(x[j],as_type<float4>(uint4(gate[offset])<<16),g);
        u=fma(x[j],as_type<float4>(uint4(up[offset])<<16),u);
    }
    float a=simd_sum((g.x+g.y)+(g.z+g.w));
    float b=simd_sum((u.x+u.y)+(u.z+u.w));
    if(!lane)y[row]=(a/(1.0f+exp(-a)))*b;
}
"""

def lower(root):
    memory=Path("build/capture/e122/memory.json")
    for file,sha in ((BASE/"graph.inc","a2b9517f718be0ab17edc7ea7e6359106ffb85ab68bf2611d60d93ec9b4507ce"),
                     (BASE/"window.inc","1ed7acd3216eeb05be28bd0bf80193876b5b5bb2f6b5285e45812abc745d6d63"),
                     (BASE/"straight.inc","611025bc85edbdcaf56e8e78f8f2632ebb97fe20e3e602b6dcc5edab9d5945d3"),
                     (memory,"5d4a14ce68a6bb71909f6eb9f0ceade5254022475e67cbc9aea3448c4389c443")):
        require(digest(file.read_bytes())==sha,"unsupported deployment")
    slots=json.loads(memory.read_text())["slots"]
    a,c=linked(BASE,False)
    src=(BASE/"straight.inc").read_text()
    count=0
    for j,op in enumerate(c):
        if op[0]!=19:continue
        gate,up,act=c[j-2:j+1]
        require(all(action[0]==0 for action in a[j-2:j+1]) and
                gate[:4]==up[:4]==(18,3072,2,98304) and act[:4]==(19,3072,2,3072)
                and gate[4]==up[4] and act[4:6]==(gate[8],up[8]),"pattern")
        x,y=gate[4],act[8]
        require(y+12288<=x or x+4096<=y,"in-place projection")
        for first,call in ((j-2,gate),(j-1,up)):
            require(any(s.get("first")==first and s["last"]==j and s["bytes"]==12288 and
                        s["storage"]=="float32" and s["offset"]==call[8] for s in slots),"live temporary")
            require(any("first" not in s and s["bytes"]==3072*1024*2 and
                        s["storage"]=="bf16" and s["offset"]==call[5] for s in slots),"constant")
        old="\n".join(f"    ordinary<2>(w.step[{k}],{t},{p},{q},0,{o});"
                      for k,_,_,t,p,q,_,_,o in (gate,up,act))
        require(src.count(old)==1,"linked schedule")
        src=src.replace(old,f"""    if(w.fuse)ordinary<3>(w.fused,98304,{x},{gate[5]},{up[5]},{y});
    else{{
{old}
    }}""")
        count+=1
    require(count==28,"coverage")
    print("regions",count,"saved dispatches",count*2,"saved intermediate bytes read + written",count*4*3072*4)
    for p in BASE.iterdir():
        if p.name!="straight.inc" and (p.name=="data.bin" or p.suffix in (".archive",".metallib",".inc")):
            (root/p.name).hardlink_to(p)
    (root/"straight.inc").write_text(src)
    raw=compile_one(SOURCE)
    save(root,"gateAct",raw)
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-ffp-contract=off",*FLAGS,
                    "-DAIOS_JOIN_KV","-DAIOS_GATE_FUSION","-framework","Metal","-framework","Foundation",
                    "-iquote",root,"experiments/graph/window.mm","-o",root/"probe"],check=True)
    print("archive",digest(raw),"worker",digest((root/"probe").read_bytes()))

def test(root):
    def run(mode,jobs,stock=False):
        binary=BASE/"window" if stock else root/"probe"
        data=b"".join(record(ids,k) if stock else request(ids,k,r) for ids,k,r in jobs)
        p=subprocess.run([binary,mode],input=data,env=ENV,capture_output=True,timeout=180)
        require(p.returncode==0,p.stderr.decode()[-600:])
        return p.stdout
    short,long=prompt(16),prompt(4096)
    cases=[long,[42],prompt(8),prompt(31),prompt(32),prompt(255),prompt(256),prompt(257),[42]]
    jobs=[(s,5,0) for s in cases]
    gold=run("scores",jobs,True)
    require(len(gold)==len(jobs)*5*151936*4 and np.isfinite(np.frombuffer(gold,"<f4")).all(),"scores")
    both=run("scores",[(s,k,r) for r in (0,1) for s,k,_ in jobs])
    require(both==gold+gold,"logit mismatch")
    print("PASS stock and fused logits",len(gold)//4,digest(gold))
    k=33
    reference=run("generate",[(s,k,0) for s in (long,short)],True).splitlines()
    expected={len(s):unpack(line,s,k)[0] for s,line in zip((long,short),reference,strict=True)}
    jobs=[(long,k,0),(long,k,1)]
    for i in range(8):
        for s in ((short,long) if i%2==0 else (long,short)):
            for r in ((0,1) if i%4 in (0,3) else (1,0)):jobs.append((s,k,r))
    snapshot()
    results={}
    for i,((s,k,r),line) in enumerate(zip(jobs,run("generate",jobs).splitlines(),strict=True)):
        ids,v=unpack(line,s,k)
        require(ids==expected[len(s)] and v[2]>v[1] and v[4]>v[3],"decode")
        print("trial",i,len(s),r,*v)
        if i>=2:results.setdefault((len(s),r),[]).append((v[2]-v[1],v[4]-v[3],v[2]))
    for n in (len(short),len(long)):
        x,y=(np.array(results[n,r]) for r in (0,1))
        print("length",n,"post-first tok/s",*(1000*(k-1)/np.median(t[:,0]) for t in (x,y)),
              "paired median ms saved (decode, GPU, total)",*np.median(x-y,axis=0),
              "decode wins",sum(x[:,0]>y[:,0]),"of",len(x))
    print("PASS token equality",len(jobs))

if __name__=="__main__":
    snapshot()
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:
        root=Path(tmp).resolve()
        lower(root)
        test(root)
    snapshot()
