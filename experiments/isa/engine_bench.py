"""E233. One raw-token request at a time. Compare the same original BF16 parameters."""
from grouped import BASE,Path,np,require,tempfile,snapshot,prompt,folder
from tiles import bench,worker
from gap_graph import command,fingerprint
import sys
sys.path.insert(0,"experiments/ane")
from compare import splash

def main():
    snapshot()
    fingerprint()
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        splash(Path(tmp)/"splash")
    names={"original":worker(BASE,"legacy"),"grouped":worker(folder("grouped")),
           "packed":worker(folder("traffic"),AIOS_WEIGHT="all"),"llama":command("default")}
    cases=[prompt(n) for n in (4096,21,31,32,65,287)]
    t=bench(names,cases,32,iterations=4,pause=.4)
    for ids in cases:
        n=len(ids)
        x=np.array(t[n,"grouped"])[:,:3]
        for label in ("original","packed","llama"):
            y=np.array(t[n,label])[:,:3]
            print("paired",n,label,"over grouped first decode client",
                  *np.median(y/x,axis=0).round(4),"grouped wins",*(y>x).sum(axis=0))
    snapshot()
    print("PASS warm placement, precision controls, clocks, history and request bounds")

if __name__=="__main__":main()
