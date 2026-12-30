from ffn_probe import BASE,ENV,linked,np,build,D,program,snapshot,tempfile,Path,subprocess,require,prompt,digest,sys

def weights():
    a,c=linked(BASE,True)
    return [np.fromfile(BASE/"data.bin","<u2",m*k,offset=c[j][5]).reshape(m,k)
            for j in (29,30,32) for _,m,k in [a[j]]]

def fp(x):
    return (x.astype("<u4")<<16).view("<f4").astype("f8")

def stage(root,raw,indices):
    g,u,d=raw
    other=np.setdiff1d(np.arange(len(g)),indices)
    program(root,list(map(fp,(g[indices],u[indices],d[:,indices]))),"tanh")
    (root/"remainder.bin").write_bytes(g[other].tobytes()+u[other].tobytes()+d[:,other].tobytes())

def invoke(root,mode,data=b"",**opts):
    r=subprocess.run([root/"probe",mode],env=dict(ENV,**opts),input=data,capture_output=True,timeout=90)
    if r.returncode:print(r.stderr.decode()[-1200:])
    require(r.returncode==0,mode)
    return r.stdout

def compile_probe(root,width):
    build(root,True,("-DAIOS_EVENTS",f"-DAIOS_CHANNELS={width}"))

def main():
    require(ENV.get("WITH_ANE")=="1","opt in")
    snapshot()
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:
        root=Path(tmp).resolve()
        compile_probe(root,D)
        stage(root,weights(),np.arange(D))
        invoke(root,"metal",np.array(prompt(4096)[:256],"<i8").tobytes())
        if sys.argv[1:]==["--placement"]:
            from ffn_shared import profile
            profile(root,"event pipeline PASS",6+1+2*2*6)
            return
        s=invoke(root,"shared").decode()
        print(s,end="")
        require("event pipeline PASS" in s,"event schedule")
        rows=np.array([list(map(float,l.split()[1:])) for l in s.splitlines() if l.startswith("pipeline ")])
        require(rows.shape==(27,4) and np.isfinite(rows).all() and (rows[:,2:]>0).all(),"panel")
        for k in range(3):
            panel=rows[rows[:,1]==k]
            require(list(panel[:,0])==list(range(9)),"order")
            print("slots",k,"per FFN wall_ms GPU_ms",*np.median(panel[:,2:]/6,axis=0))
            if k:
                diff=(rows[rows[:,1]==0,2]-panel[:,2])/6
                print("median paired savings ms",np.median(diff),"wins",sum(diff>0))
        require(digest((root/"combined.bin").read_bytes())=="f47fe4ee3d4f72768212e9d550eb24578af144212e9e96cb05ffe24b0b148a0b","E201 reference")
    snapshot()

if __name__=="__main__":main()
