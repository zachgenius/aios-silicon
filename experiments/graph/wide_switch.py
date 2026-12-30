"""E308 control. Alternate prompt schedules in one process on the very same allocation."""
from pathlib import Path
import re
from statistics import mean,median
import subprocess
import tempfile
from pair_time import read,unpack,snapshot,ids,wire,digest
from pair_build import replace,here
from wide_check import image,cache,invoke
from image import entry
from ir import check


def inspect(root,plan):
    tab=(root/"graph.inc").read_text().split("Call calls[]=")[1].split(";")[0]
    calls=[tuple(map(int,re.findall(r"\d+",s))) for s in re.findall(r"\{\d+,\d+,\d+,\d+,\{[\d,]+\}\}",tab)]
    active=[calls[j] for op,j,*_ in plan["binding"]["step"] if op=="CallGraph"]
    names=sorted({f"op{x[0]}" for x in active}|{"append","pick","feed","one","mergeOne"})
    codes={}
    for name in names:
        raw=(root/(name+".archive")).read_bytes()
        for span in (64,128,192):
            try:off,main=entry(raw,span)
            except ValueError:continue
            codes[name]=(digest(raw[off-span:off]),digest(main))
            break
        check(name in codes,"archive entry "+name)
    return codes,active


def build(src,dest):
    # A private benchmark build accepts a width word on each request. The
    # input and cache are unchanged. Restrict the probe to exact 4K tiles.
    for p in src.iterdir():
        if p.suffix in (".archive",".metallib",".inc",".bin"):
            (dest/p.name).symlink_to(p.resolve())
    text=(here/"bound.mm").read_text()
    text=replace(text,"static unsigned rowsAt(unsigned pos,unsigned end){","""static_assert(tile==512 && shortRows==256);
static unsigned width;
static unsigned rowsAt(unsigned pos,unsigned end){
    if(pos<end)return width;""")
    text=replace(text,"start%tile==0","start%rows==0")
    text=replace(text,'unsigned fields=mode=="eos"?3:2;','unsigned fields=3;')
    text=replace(text,"auto [n,k,eos]=hdr;",'''auto [n,k,eos]=hdr;
            width=eos;
            eos=UINT32_MAX;
            check(n==4096 && k==32 && (width==tile || width==shortRows),"width probe");''')
    source=dest/"probe.mm"
    source.write_text(text)
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-ffp-contract=off",
                    "-Wl,-dead_strip","-framework","Foundation","-framework","Metal",
                    "-iquote",dest,"-iquote",here,source,"-o",dest/"window"],check=True,timeout=120)


def main():
    snapshot()
    base,a=image("mixed")
    wide,b=image("wide")
    x,u=inspect(base,a)
    y,v=inspect(wide,b)
    check(x==y and len(x)==23 and a["binding"]["step"]==b["binding"]["step"],"step code")
    check(all(p[:4]==q[:4] for p,q in zip(u,v,strict=True)),"active dispatch")
    print("identical active programs",len(x),"ordinary calls",len(u),
          "changed offset records",sum(p!=q for p,q in zip(u,v)))
    data=wire("mixed",32)
    def row(n):return data[:8]+n.to_bytes(4,"little")+data[8:]
    with tempfile.TemporaryDirectory(dir="build/isa") as d:
        path=Path(d).resolve()
        build(wide,path)
        print("switch",digest((path/"window").read_bytes()),"fixture",digest(data))
        ref,_=invoke(base,"scores",data)
        out,log=invoke(path,"scores",row(256)+row(512))
        check(log.count("GPU Apple M3 Max")==1 and out==ref+ref,"scores")
        print("exact scores",digest(ref))
        for n in (256,512):
            state=cache(path,row(n),946634752)
            check(state=="ef11e75db0223274311541d7b1d3f692d8a7dbcc3e63c64b910e6611d6c5ea45","E306 active state")
            print(n,"exact state",state)
        times={}
        with subprocess.Popen([path/"window","generate"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as p:
            try:
                import time
                gold=None
                for j in range(-1,8):
                    for n in ((256,512) if j%2==0 else (512,256)):
                        time.sleep(.24)
                        started=time.monotonic()
                        line=read(p,row(n))
                        wall=(time.monotonic()-started)*1000
                        seq,t=unpack(line,ids,32)
                        commands,first,total,fg,tg=t.tolist()
                        if gold is None:gold=seq
                        check(commands==4096//n+1 and seq==gold and 0<fg<=first<total<=wall+.2
                              and first<1550 and total-first<410,"trial")
                        values=(first,total-first,wall,fg,tg-fg)
                        print("switch_trial",j,n,*[round(x,6) for x in values])
                        if j>=0:times[j,n]=values
            finally:p.stdin.close()
            check(p.wait(timeout=30)==0 and p.stderr.read().count(b"GPU Apple M3 Max")==1,"resident worker")
        for i,name in enumerate(("first","decode","wall","firstGPU","decodeGPU")):
            t=[times[j,256][i]-times[j,512][i] for j in range(8)]
            print(name,"mean saved",round(mean(t),4),"median",round(median(t),4),"positive",sum(x>0 for x in t))
    print("PASS shared worker, original logits, active state and reverse order")


if __name__=="__main__":main()
