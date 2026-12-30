"""E220. Effective read throughput and two-row reuse on the linked deployment."""
from four import lower,linked,BASE,snapshot,Path,require,subprocess,tempfile,np,digest,kernels,FMA
from causal_pack import compile_one,save
import re

STREAM="""#include <metal_stdlib>
using namespace metal;
kernel void probe(device const uint4* w [[buffer(0)]],device uint* out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]){
    uint lane=i%32,base=i/32*256+lane;
    uint4 t=0;
    for(uint j=0;j<256;j+=32)t+=w[base+j];
    uint v=simd_sum((t.x+t.y)+(t.z+t.w));
    if(!lane)out[i/32]=v;
}
"""

def run(root):
    lower(root,2)
    source=(root/"four.metal").read_text()
    header=source.split("kernel void multi")[0]
    save(root,"stream",compile_one(STREAM))
    sizes={}
    for i,s in kernels(BASE/"graph.inc"):
        if FMA not in s:continue
        sizes[i]=4*int(re.search(r"row\*(\d+)",s)[1])
        body=source.split(f"kernel void multi{i}(")[1].split("kernel void multi")[0]
        save(root,"two"+str(i),compile_one(header+"kernel void probe("+body))
    _,calls=linked(BASE,False)
    rows=[]
    total=0
    pitch=611840
    out=0
    for k,m,argc,t,x,w,_,_,_ in calls:
        if k not in sizes:continue
        require(k<32 and t==32*m and 4*max(m,sizes[k])<=pitch and m%64==0,"shape")
        rows.append(f"{{{k},{m},{w},{out}}}")
        total+=m*sizes[k]*2
        out+=2*pitch
    size=1192136704
    require(total==1191968768 and len(rows)==197 and
            all(w+2*m*sizes[k]<=size for k,m,_,_,_,w,*_ in calls if k in sizes),"extent")
    (root/"plan.inc").write_text(f"constexpr size_t bytes={size},pitch={pitch},footprint={out};\n"
        "struct Op{unsigned k,m,offset,out;};constexpr Op plan[]={"+",".join(rows)+"};\n")
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-framework","Metal",
                    "-framework","Foundation","-iquote",root,"experiments/ane/stream.mm","-o",root/"probe"],check=True)
    print("plan",digest((root/"plan.inc").read_bytes()),"bytes",size,total)
    p=subprocess.check_output([root/"probe",BASE],text=True,timeout=90)
    print(p,end="")
    times=np.full((12,4),np.nan)
    for s in p.splitlines()[1:]:
        _,j,k,t=s.split()
        times[int(j),int(k)]=float(t)
    require(np.isfinite(times).all() and times.min()>0,"panel")
    for i,name in enumerate(("stream","single","serial2","shared2")):
        t=np.median(times[:,i])
        print(name,"GPU ms",t,"logical GB/s",([size,total,total*2,total][i]/t/1e6))
    print("shared wins",sum(times[:,3]<times[:,2]),"median speedup",np.median(times[:,2]/times[:,3]))

if __name__=="__main__":
    snapshot()
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:run(Path(tmp).resolve())
    snapshot()
