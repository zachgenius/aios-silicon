"""E224. Resident generation, matching batch sizes and a separate offline Splash check."""
import itertools,os,secrets,socket,time
from contextlib import ExitStack
from dual import BASE,build,read,snapshot,digest,Path,np,require,ENV,packet,prompt,tempfile,record,parse,unpack,subprocess
from dispatch import choose,policy,evidence
from gap_graph import EXE,command,payload,placement
import hashlib

def splash(root):
    print(subprocess.check_output(["splash","--version"],text=True).strip())
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    env=dict(os.environ,SPLASH_DATA_DIR=str(root),SPLASH_API_KEY=secrets.token_hex(24))
    args=["splash","serve","--offline","--language-only","--no-webui","--host","127.0.0.1",
          "--port",str(port),"--model","local/qwen3","--model-dir","build/capture/perf/compare.gguf"]
    with subprocess.Popen(args,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as p:
        try:log=p.communicate(timeout=35)[0]
        except subprocess.TimeoutExpired:
            p.terminate()
            p.communicate(timeout=15)
            raise ValueError("Splash startup changed, review compatibility")
        match="unsupported GGUF model architecture: qwen3"
        require(p.returncode and match in log,log[-240:])
        print("Splash offline compatibility",match)

def external(root):
    cmd=["xcrun","clang++","-std=c++20","-O3","-Wno-deprecated-declarations"]
    for lib in ("llama.cpp","ggml"):
        path=f"/opt/homebrew/opt/{lib}"
        cmd.extend(["-I"+path+"/include","-L"+path+"/lib"])
    subprocess.run([*cmd,"experiments/ane/external.cpp","-lllama","-lggml","-lggml-base",
                    "-o",root/"external"],check=True)
    print("paired external",digest((root/"external").read_bytes()))

def panel(root,paired,padded=False):
    confirm=os.environ.get("AIOS_CONFIRM")=="1"
    names=("aios","default") if confirm else ("aios","default","f32")
    orders=[names,*([names,names[::-1],names[::-1],names] if confirm else itertools.permutations(names))]
    k=33 if paired else 64
    admitted=policy(evidence())
    with ExitStack() as ctx:
        workers={}
        logs={}
        for key in names:
            if key=="aios":
                cmd,env=[root/"dual" if paired else BASE/"window","generate"],ENV
            elif paired:cmd,env=[root/"external",key],ENV
            else:cmd,env=command("auto32" if key=="f32" else "default")
            logs[key]=root/(key+".log")
            f=ctx.enter_context(logs[key].open("wb"))
            workers[key]=ctx.enter_context(subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,stderr=f))
        try:
            shapes=[(4096,512),(16,21)] if paired else [(4096,)]
            for lengths in ([(16,21)] if padded else shapes):
                inputs=[prompt(n) for n in lengths]
                if paired:inputs[1][0]=42
                plan=choose(lengths,k,admitted)
                require(plan==("shared" if paired else "serial"),"policy")
                data=packet(*inputs,k) if paired else record(inputs[0],k)
                print("fixture",lengths,k,plan,digest(data))
                if padded:print("short-pair padded tile diagnostic")
                times={key:[] for key in names}
                histories={}
                for j,order in enumerate(orders,-1):
                    snapshot()
                    for key in order:
                        raw=data if paired or key=="aios" else payload(key,inputs[0],k)
                        if padded and key=="aios":raw=packet(*inputs,k,2)
                        if confirm:time.sleep(2)
                        start=time.monotonic()
                        line=read(workers[key],raw)
                        wall=(time.monotonic()-start)*1000
                        if key=="aios":
                            if paired:
                                ids,dt,_=parse(line,k)
                                first=float(line.split()[1])
                            else:
                                row,v=unpack(line,inputs[0],k)
                                ids,first,dt=[row],v[1],v[2]-v[1]
                        else:
                            a,b,*tail=line.split()
                            first=float(a)
                            dt=float(b) if paired else float(b)-first
                            ids=np.array(tail,dtype=int).reshape(len(inputs),k).tolist()
                        require(0<first and 0<dt and first+dt<=wall+.1 and np.isfinite(wall),"clock")
                        require(histories.setdefault(key,ids)==ids,"unstable history")
                        print("trial",j,key,first,dt,wall)
                        if j>=0:times[key].append([first,dt,wall])
                if padded:require(histories["aios"]==histories["default"],"padded history")
                for key in names:
                    a=np.asarray(times[key])
                    first,dt,wall=np.median(a,axis=0)
                    match=[sum(x==y for x,y in zip(row,ref,strict=True))
                           for row,ref in zip(histories[key],histories["aios"],strict=True)]
                    print("summary",lengths,key,"matching IDs",match,"hash",digest(repr(histories[key]).encode()),
                          "first decode client ms",first,dt,wall,"aggregate decode tok/s",1000*len(inputs)*(k-1)/dt,
                          "wall range",a[:,2].min(),a[:,2].max(),"AIOS wins vs route",*(np.sum(times["aios"]<a,axis=0)))
        finally:
            for p in workers.values():p.stdin.close()
            for key,p in workers.items():
                if p.wait(timeout=15):print(key,logs[key].read_text()[-450:])
        for key,p in workers.items():
            require(not p.returncode,"worker")
            log=logs[key].read_text()
            if key=="aios":placement(key,log,False)
            elif not paired:placement("auto32" if key=="f32" else "default",log,False)
            else:
                fmt="f32" if key=="f32" else "f16"
                require("offloaded 29/29" in log and f"K ({fmt})" in log and f"V ({fmt})" in log,"paired placement")
                print("external 29/29",fmt,"two sequences")
    print("PASS sizes, clocks, histories, placement",paired)

if __name__=="__main__":
    snapshot()
    with Path("build/capture/perf/compare.gguf").open("rb") as f:
        sha=hashlib.file_digest(f,"sha256").hexdigest()
    require(sha=="0e5694b8d66c308be7ddb68a052acf3ede5151db6d4a2ef9879305d3b04ee89f","repack")
    print("BF16",sha,"joined",digest((BASE/"window").read_bytes()),"external",digest(EXE.read_bytes()))
    print("confirmation",os.environ.get("AIOS_CONFIRM")=="1")
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:
        root=Path(tmp).resolve()
        splash(root/"splash")
        external(root)
        build(root)
        panel(root,False)
        panel(root,True)
        if os.environ.get("AIOS_PAD_COMPARE")=="1":
            fast=root/"padded"
            fast.mkdir()
            (fast/"external").hardlink_to(root/"external")
            build(fast,extra=("-DAIOS_TAIL_TEST",))
            panel(fast,True,True)
    snapshot()
