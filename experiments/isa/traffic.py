"""E232. Lossless BF16 exponent windows with per-SIMD raw fallback."""
import hashlib
from grouped import (BASE,ENV,Path,np,require,tempfile,subprocess,digest,record,prompt,snapshot,
                     linked,kernels,FMA,folder,compile_host,save,compile_one,program,link,re)
from tiles import bench,worker

def encode(raw):
    blocks=raw.reshape(-1,128)
    expo=(blocks>>7)&255
    lo=expo.min(axis=1)
    escape=(expo.max(axis=1)-lo>15)|(lo==255)
    # 64-byte aligned variable blocks. Each subgroup reads one descriptor,
    # one uchar4 per lane for signs/mantissas and one ushort for exponents.
    size=(escape.astype("<u4")+3)
    ix=np.cumsum(size,dtype="<u4")-size
    table=ix|np.where(escape,255,lo).astype("<u4")<<24
    require(ix[-1]<1<<24 and len(table)%16==0,"descriptor")
    buf=np.zeros((int(ix[-1]+size[-1]),64),dtype=np.uint8)
    addr=ix[:,None]+np.arange(3)
    low=((blocks&127)|((blocks>>8)&128)).astype(np.uint8)
    e=(expo-lo[:,None]).reshape(-1,32,4)
    packed=e[:,:,0]|e[:,:,1]<<4|e[:,:,2]<<8|e[:,:,3]<<12
    buf[addr[:,:2]]=low.reshape(-1,2,64)
    buf[ix+2]=packed.view(np.uint8)
    buf[ix[escape,None]+np.arange(4)]=blocks[escape].view(np.uint8).reshape(-1,4,64)
    return table,buf,int(escape.sum())

def restore(table,buf):
    ix=table&0xffffff
    lo=table>>24
    a=buf[ix[:,None]+np.arange(2)].reshape(-1,128).astype("<u2")
    b=buf[ix+2].view("<u2")
    e=(b[:,:,None]>>np.array([0,4,8,12],"<u2")&15).reshape(-1,128)
    x=((a&127)|((a&128)<<8)|((lo.astype("<u2")[:,None]+e)<<7))
    mask=lo==255
    x[mask]=buf[ix[mask,None]+np.arange(4)].reshape(-1,256).view("<u2")
    return x

def fixed_slab(table,data,x):
    # Move the sparse raw blocks to the end so common blocks have no
    # address dependency on the descriptor. Check both kinds on the CPU.
    bad=(table>>24)==255
    at=table&0xffffff
    dense=data[at[:,None]+np.arange(3)]
    raw=data[at[bad,None]+np.arange(4)]
    dense[bad]=0
    index=np.arange(len(table),dtype="<u4")*3
    index[bad]=len(table)*3+np.arange(len(raw),dtype="<u4")*4
    out=np.concatenate([dense.reshape(-1,64),raw.reshape(-1,64)])
    local=(table&0xff000000)|index
    require(np.array_equal(restore(local,out),x),"fixed stride roundtrip")
    return dense,raw,bad

def pack_weights(root,fixed):
    src=dict(kernels(BASE/"graph.inc"))
    ops,calls=linked(BASE,False)
    info={}
    total=escapes=0
    with (root/"lossless.bin").open("wb") as f:
        for (op,_,_),c in zip(ops,calls,strict=True):
            i,n,_,_,_,w,*_=c
            if op or FMA not in src[i]:continue
            width=int(re.search(r"row\*(\d+)",src[i])[1])*4
            require(w not in info and width%128==0 and f.tell()%256==0,"packing ABI")
            blocks=n*width//128
            total+=blocks
            info[w]=(i,f.tell())
            a=np.memmap(BASE/"data.bin",mode="r",offset=w,dtype="<u2",shape=(blocks,128))
            # Reserve one descriptor per block. Stream large vocabulary slabs.
            start=f.tell()
            f.seek(start+4*blocks)
            units=blocks*3 if fixed else 0
            for j in range(0,blocks,32768):
                x=a[j:j+32768]
                table,data,bad=encode(x)
                require(np.array_equal(x,restore(table,data)),"BF16 round trip")
                if fixed:
                    dense,raw,mask=fixed_slab(table,data,x)
                    table&=0xff000000
                    table[mask]|=units+4*np.arange(bad,dtype="<u4")
                    f.seek(start+4*blocks+j*192)
                    f.write(dense.tobytes())
                    data=raw.reshape(-1,64)
                else:
                    table+=units
                require(units+len(data)<1<<24,"address")
                f.seek(start+4*j)
                f.write(table.tobytes())
                f.seek(start+4*blocks+units*64)
                f.write(data.tobytes())
                units+=len(data)
                escapes+=bad
            f.write(bytes(-f.tell()%256))
        nbytes=f.tell()
    require(len(info)==197 and 0<escapes<total and nbytes<2**32,"coverage")
    with (root/"lossless.bin").open("rb") as f:sha=hashlib.file_digest(f,"sha256")
    print("lossless roundtrip matrices",len(info),"blocks",total,"raw fallback",escapes,
          "original",total*256,"payload with descriptors and alignment",nbytes,
          "head",nbytes-info[0][1],"sha256",sha.hexdigest())
    (root/"lossless.inc").write_text(f"static constexpr size_t packedBytes={nbytes};\n"+
        "static constexpr unsigned char expected[]={"+",".join(map(str,sha.digest()))+"};\n")
    for i in sorted({k for k,_ in info.values()}):
        s=src[i]
        width=int(re.search(r"row\*(\d+)",s)[1])//32
        rows=int(re.search(r"row=q%(\d+)",s)[1])
        a=s.index("device const ushort4* w=")
        b=s.index("device const float4* x=",a)
        s=s[:a]+f"""device const uint* table=(device const uint*)rawb;
    device const uchar* data=(device const uchar*)(table+{rows*width});
    """+s[b:]
        s=s.replace("float4 v=as_type<float4>(uint4(w[j])<<16);",f"""
        uint header=table[row*{width}+j/32],base=header>>24;
        device const uchar* p=data+64*(header&0xffffff);
        uint4 bits;
        if(base==255)bits=uint4(((device const ushort4*)p)[lane]);
        else{{
            uint4 low=uint4(((device const uchar4*)p)[lane]);
            uint ex=((device const ushort*)(p+128))[lane];
            uint4 delta=(uint4(ex)>>uint4(0,4,8,12))&15;
            bits=(low&127)|((low&128)<<8)|((delta+base)<<7);
        }}
        float4 v=as_type<float4>(bits<<16);""")
        if fixed:
            s=s.replace("p=data+64*(header&0xffffff);",f"p=data+192*(row*{width}+j/32);")
            s=s.replace("if(base==255)bits=","if(base==255){p=data+64*(header&0xffffff);bits=")
            s=s.replace("[lane]);\n        else","[lane]);}\n        else")
            require("p=data+192*" in s and "[lane]);}" in s,"fixed offset")
        require("uint header=" in s,"load")
        save(root,"lossless"+str(i),compile_one(s))
    return info

def build(fixed):
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="traffic-")).resolve()
    link(root,folder("grouped"))
    info=pack_weights(root,fixed)
    code=program(root)
    hits=0
    def sub(match):
        nonlocal hits
        i,threads,x,w,y=map(int,match.groups())
        if w not in info or i!=info[w][0]:return match[0]
        hits+=1
        return f"projection({i},{threads},{x},{w},{info[w][1]},{y});"
    code=re.sub(r"ordinary<2>\(w.step\[(\d+)\],(\d+),(\d+),(\d+),0,(\d+)\);",sub,code)
    require(hits==197,"all projections")
    (root/"straight.inc").write_text(code)
    compile_host(root,["-DAIOS_JOIN_KV","-DAIOS_GROUPED","-DAIOS_LOSSLESS"])
    return root

def run():
    snapshot()
    raw=np.arange(65536,dtype="<u2").reshape(-1,128)
    raw[0,1]=0xffff
    table,data,bad=encode(raw)
    require(bad and np.array_equal(raw,restore(table,data)),"exception")
    fixed=ENV.get("VM_STAGE")=="fixed_reads"
    print("fixed stride",fixed)
    root=build(fixed)
    ids=[prompt(4096),[42],prompt(21),prompt(33),prompt(257),prompt(21)]
    wire=b"".join(record(x,8) for x in ids)
    opts={}
    for name in (("raw","previous","all") if fixed else ("raw","head","all")):
        cmd,env=(worker(folder("traffic"),AIOS_WEIGHT="all") if name=="previous"
                 else worker(root,AIOS_WEIGHT=name))
        p=subprocess.run([cmd[0],"scores"],env=env,input=wire,capture_output=True,timeout=150)
        require(p.returncode==0 and len(p.stdout)==len(ids)*8*151936*4,p.stderr.decode()[-700:])
        if name=="raw":gold=p.stdout
        require(p.stdout==gold,"scores "+name)
        opts[name]=(cmd,env)
        print("checked",name,digest(p.stdout))

    snapshot()
    t=bench(opts,[prompt(4096),prompt(21)],32,iterations=6,pause=.35)
    for n in (4096,21):
        base=np.array(t[n,"raw"])[:,1]
        for name in list(opts)[1:]:
            dt=np.array(t[n,name])[:,1]
            print("decode",n,name,"paired speedup",float(np.median(base/dt)),"wins",int((base>dt).sum()),"/ 6")
    snapshot()
    Path("build/isa","fixed_reads" if fixed else "traffic").write_text(str(root)+"\n")
    print("PASS full scores, lossless weights and timed histories")

if __name__=="__main__":run()
