"""E216. Same resident 1536 x 1024 FP16 projection on three devices."""
from calibrate import stage,read_data,splits,OUT,np,snapshot,Path,require,subprocess,tempfile,ENV

def run(root,x,n):
    stage(root)
    p=root/"ffn.mil"
    p.write_text(p.read_text().replace(", 1, 64]",f", 1, {n}]"))
    scale,shift=np.fromfile(root/"transform.bin","<f4").reshape(2,-1)
    features=(x[:n]*scale-shift).astype("<f2")
    features.T.tofile(root/"input.bin")
    w=np.fromfile(root/"heads.bin","<f2").reshape(-1,1024)
    ref=w.astype("f8")@features.astype("f8").T
    subprocess.run(["xcrun","clang++","-O3","-std=c++20","-fobjc-arc",f"-DWIDTH={n}",
                    "-framework","Metal","-framework","IOSurface","-framework","Foundation",
                    "experiments/ane/cost.mm","-o",root/"cost"],check=True)
    lines=subprocess.check_output([root/"cost"],env=ENV,timeout=60,text=True).splitlines()
    print(lines[0])
    data=np.array([list(map(float,l.split()[1:])) for l in lines if l.startswith("time ")])
    require(data.shape==(204,8) and np.isfinite(data).all() and (data[:,3]>0).all(),"panel")
    for rows in (1,n):
        for r,name in enumerate(("NEON","Metal","ANE")):
            v=np.fromfile(root/f"{rows}-{r}.bin","<f2").reshape(1536,n)[:,:rows]
            error=np.linalg.norm(v-ref[:,:rows])/np.linalg.norm(ref[:,:rows])
            require(error<.01,"score error")
            times=data[(data[:,0]==rows)&(data[:,2]==r)&(data[:,1]<18)]
            require(list(times[:,1])==list(range(18)),"trials")
            print("samples",rows,name,*times[:,3])
            print("width",n,"useful",rows,name,"relative",error,
                  "median us total in call out GPU",*np.median(times[:,3:],axis=0),
                  "p95",np.percentile(times[:,3],95),"per useful",np.median(times[:,3])/rows)

        pair=data[(data[:,0]==rows)&(data[:,1]>=18)]
        g,a=[pair[pair[:,2]==r] for r in (1,2)]
        require(all(list(t[:,1])==list(range(18,42)) for t in (g,a)),"pairs")
        print("adjacent",n,rows,"GPU ANE median us",np.median(g[:,3]),np.median(a[:,3]),
              "ANE wins",int(sum(a[:,3]<g[:,3])),"of 24")
        print("adjacent savings us",*(g[:,3]-a[:,3]))

if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    snapshot()
    x,_=read_data("cal",splits()[1])
    for n in (32,64,256):
        with tempfile.TemporaryDirectory(dir="build/ane") as tmp:run(Path(tmp).resolve(),x,n)
    snapshot()
