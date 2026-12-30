"""E201. Check one actual split, its local error and one residual substitution."""
from ffn_probe import (BASE,ENV,Path,D,H,N,np,subprocess,tempfile,build,digest,linked,program,
                       prompt,require,snapshot,sys)
from test_window import record
from placement import verify_events
import uuid
import xml.etree.ElementTree as ET


def profile(root,marker="shared PASS pairs=2",count=3):
    trace=Path(tempfile.mkdtemp(dir="build/ane",prefix="ffn-trace.")).resolve()
    tag="aios-"+str(uuid.uuid4()).upper()
    p=root/"ffn.mil"
    require(p.read_text().count("aios-silicon")==1,"tag")
    p.write_text(p.read_text().replace("aios-silicon",tag))
    def run(*args):
        with (trace/"log").open("ab") as log:
            subprocess.run(["xcrun","xctrace",*args],stdout=log,stderr=log,check=True,timeout=120)
    print("trace",trace.name,"tag",tag)
    run("record","--no-prompt","--env","WITH_ANE=1","--env","AIOS_TILE=square","--template","Core ML",
        "--instrument","Neural Engine","--time-limit","30s","--output",trace/"ffn.trace",
        "--target-stdout",trace/"messages","--launch","--",root/"probe","place")
    run("export","--input",trace/"ffn.trace","--toc","--output",trace/"toc.xml")
    run("export","--input",trace/"ffn.trace","--xpath",'/trace-toc/run[@number="1"]/data/table[@schema="ane-hw-intervals"]',
        "--output",trace/"hw.xml")
    processes=ET.parse(trace/"toc.xml").findall("./run[@number='1']/info/target/process")
    require(len(processes)==1 and all(processes[0].get(k)==v for k,v in {
        "type":"launched","name":"probe","arguments":"place","return-exit-status":"0"}.items()),"launch")
    require(marker in (trace/"messages").read_text(),"completed")
    verify_events(ET.parse(trace/"hw.xml").getroot(),tag,count)
    print("PASS tagged load and",count,"physical predictions",digest((trace/"hw.xml").read_bytes()))


def main(root,placement):
    snapshot()
    build(root,shared=True)
    actions,calls=linked(BASE,True)
    def raw(i):
        _,m,k=actions[i]
        return np.fromfile(BASE/"data.bin","<u2",m*k,offset=calls[i][5]).reshape(m,k)
    def convert(t):
        return (t.astype("<u4")<<16).view("<f4").astype("f8")
    g,u,d=map(raw,(29,30,32))
    program(root,list(map(convert,(g[:D],u[:D],d[:,:D]))),"tanh")
    (root/"remainder.bin").write_bytes(g[D:].tobytes()+u[D:].tobytes()+d[:,D:].tobytes())
    print("program",digest((root/"ffn.mil").read_bytes()))
    def run(mode,data=b""):
        return subprocess.run([root/"probe",mode],env=ENV,input=data,capture_output=True,check=False,timeout=120)
    def checked(mode,data=b""):
        r=run(mode,data)
        require(r.returncode==0,r.stderr.decode()[-800:])
        return r.stdout
    ids=prompt(4096)
    checked("metal",np.asarray(ids[:N],"<i8").tobytes())
    x=np.fromfile(root/"x.bin","<f4").reshape(N,D)
    require(digest(x.tobytes())=="e31a661cac6aa9cd3ef99ea9721c2541b4f8cd7782af4b92a17302504064af74","E200 input")
    if placement:
        profile(root)
        return
    lines=checked("shared").decode().splitlines()
    print(*lines,sep="\n")
    require(lines[-1]=="shared PASS pairs=12","complete")
    by={0:[],1:[]}
    for i,line in enumerate(lines[:-1]):
        r=line.split()
        j,split=map(int,r[1:3])
        vals=list(map(float,r[3:]))
        require(r[0]=="row" and j==i//2 and split==(j+i%2)%2 and len(vals)==6 and
                np.isfinite(vals).all() and min(vals)>=0 and vals[0]>=vals[2]>0 and
                vals[4]<=min(vals[2],vals[3])+1e-6,"trial")
        by[split].append(vals)
    require(len(by[0])==len(by[1])==12,"count")
    for split,v in by.items():print("median ms total pack GPU eval overlap join",split,*np.median(v,axis=0))
    diff=np.array(by[0])[:,0]-np.array(by[1])[:,0]
    print("paired savings ms",np.median(diff),"wins",sum(diff>0))
    gate=x@convert(g).T
    full=(gate/(1+np.exp(-gate))*(x@convert(u).T))@convert(d).T
    for name in ("metal","combined"):
        val=np.fromfile(root/(name+".bin"),"<f4").reshape(N,D)
        rel=np.linalg.norm(val-full)/np.linalg.norm(full)
        print(name,"FFN relative",rel,"hash",digest(val.tobytes()))
        require(rel<(1e-4 if name=="metal" else .05),"local sanity")
    for n in (N,len(ids)):
        data=record(ids[:n],8)
        # Negative control. A change at this edge with a saved original GPU
        # result would invalidate the interpretation of the intervention.
        value=root/"combined.bin"
        saved=value.read_bytes()
        try:
            value.write_bytes((root/"metal.bin").read_bytes())
            control=checked("scores",data)
        finally:
            value.write_bytes(saved)
        out=checked("scores",data)
        a,b=np.frombuffer(out,"<f4").reshape(2,8,151936)
        require(control==a.tobytes()*2,"GPU substitution drift")
        print("saved GPU substitution exact",n,digest(control))
        ref=subprocess.run([BASE/"window","scores"],env=ENV,input=data,capture_output=True,timeout=120,check=True)
        require(a.tobytes()==ref.stdout and np.isfinite(b).all() and b.tobytes()!=ref.stdout,"reference or inactive")
        rel=np.linalg.norm(b.astype("f8")-a,axis=1)/np.linalg.norm(a.astype("f8"),axis=1)
        matches=int((a.argmax(1)==b.argmax(1)).sum())
        print("sensitivity",n,digest(data),"max rel",rel.max(),"IDs",matches,"of 8","gate",bool(rel.max()<1e-4 and matches==8))
    snapshot()
    print("PASS block control and one-substitution measurement only")


if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:
        main(Path(tmp).resolve(),sys.argv[1:]==["--placement"])
