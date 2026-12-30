"""Dense matrix lowering for fixed-shape graphs. The caller owns the graph and arena."""
from pathlib import Path
import sys
from ir import check

# The archive utilities also support the separate linked worker.
sys.path.append(str(Path(__file__).resolve().parents[1]/"isa"))
from dense_codegen import direct_loop


def lower(g,op,args,out,formats,scalar,tile):
    if (op not in ("linear","matmul") or not g.attrs.get(out.slot,{}).get("matrix")
            or len(args) not in (2,3) or formats[0]!="float32"
            or formats[1] not in ("float32","bf16") or formats[2:] not in ((),("float32",))):
        return None
    x,w=args[:2]
    if w.slot not in g.constants or len(w.shape)!=2:
        return None
    linear=op=="linear"
    cols,k=w.shape if linear else w.shape[::-1]
    check(x.shape[-1]==k and out.shape==x.shape[:-1]+(cols,),"dense contract")
    check(len(args)==2 or args[2].shape==(cols,),"dense bias")
    rows=x.count//k
    if tile is None:
        # E276-278 on M3 Max. Avoid the overhead on very small projections.
        # Leave unmeasured BF16 geometries on the original vector path.
        if rows<32 or min(cols,k)<128:
            return None
        if formats[1]=="bf16":
            if min(cols,k)<1024 or (cols|k)%32:
                return None
            tile=32
        else:
            tile=8
    check(tile in (8,16,32),"matrix tile")
    if min(rows,cols)<tile or k<8:
        return None
    # Full groups each own one tile. Scalar lanes cover the right strip above
    # the last full row, then the entire bottom strip including the corner.
    h,n=rows//tile*tile,cols//tile*tile
    main=(h//tile)*(n//tile)*32
    right=h*(cols-n)
    rem=right+(rows-h)*cols
    tail=""
    if rem:
        index=f"{h*cols}u+t"
        if right:
            index=f"t<{right}u?(t/{cols-n}u)*{cols}u+{n}u+t%{cols-n}u:{h*cols}u+t-{right}u"
        tail=f"""
        if(i>={main}u){{
            uint t=i-{main}u;
            if(t>={rem}u)return;
            uint dst={index};
            {{ uint i=dst; {scalar} }}
            return;
        }}
        """
    loop=direct_loop(formats[1],linear,cols,k,tile//8)
    # The same bias row is read at every row of an 8x8 fragment. A zero
    # stride broadcasts it without assuming a per-lane element mapping.
    scratch=""
    if k%8==0:
        finish="" if len(args)==2 else """
        for(uint v=0;v<F;v++){
            simdgroup_float8x8 add;
            simdgroup_load(add,c+col+v*8,0);
            for(uint u=0;u<F;u++){
                acc[u][v].thread_elements()[0]+=add.thread_elements()[0];
                acc[u][v].thread_elements()[1]+=add.thread_elements()[1];
            }
        }
        """
        finish+=f"""
        for(uint u=0;u<F;u++)for(uint v=0;v<F;v++)
            simdgroup_store(acc[u][v],o+(row+u*8)*{cols}u+col+v*8,{cols}u);
        """
    else:
        scratch="threadgroup float tiles[4*T*T];"
        # Uneven K needs scalar products before adding bias.
        addr=f"cc*{k}u+j" if linear else f"j*{cols}u+cc"
        correction=f"for(uint j={k//8*8}u;j<{k}u;j++)s+=a[rr*{k}u+j]*b[{addr}];"
        bias="+c[cc]" if len(args)==3 else ""
        finish=f"""
        threadgroup float* tile=tiles+(i/32%4)*T*T;
        for(uint u=0;u<F;u++)for(uint v=0;v<F;v++)
            simdgroup_store(acc[u][v],tile+u*8*T+v*8,T);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for(uint t=i%32;t<T*T;t+=32){{
            uint rr=row+t/T,cc=col+t%T;
            float s=tile[t];
            {correction}
            o[rr*{cols}u+cc]=s{bias};
        }}
        """
    shader=f"""constexpr uint T={tile},F=T/8;
        {scratch}
        {tail}
        uint row=(i/32/{n//tile}u)*T,col=(i/32%{n//tile}u)*T;
        {loop}
        {finish}"""
    threads=main+(rem+31)//32*32
    return shader,threads,dict(op=op,rows=rows,cols=cols,k=k,storage=formats[1],
                               bias=len(args)==3,tile=tile,tiles=main//32,scalar_outputs=rem,
                               inner_tail=k%8,threads=threads)


def archive_kernels(root,parts,*,name_prefix="op",indirect=False):
    """Use the existing M3 Max offline driver, one strict archive per pipeline."""
    from causal_pack import compile_one,save
    from probes import digest
    check(Path("build/isa/probe").is_file(),"build the archive driver first")
    prefix="\n".join(parts[:4])+"\n"
    result=[]
    for i,src in enumerate(parts[4:]):
        name="kernel void k"+str(i)+"("
        check(src.startswith(name),"kernel order")
        blob=compile_one(prefix+src.replace(name,"kernel void probe(",1),indirect=indirect)
        save(root,name_prefix+str(i),blob)
        result.append(digest(blob))
    return result


def archive_replay(root):
    from causal_pack import compile_one,save
    from probes import digest
    control=Path(__file__).with_name("replay.hpp").read_text().split('R"MSL(',1)[1].split(')MSL"',1)[0]
    hashes={}
    for key in ("choose","advance"):
        sig="kernel void "+key+"("
        check(control.count(sig)==1,"replay control ABI")
        raw=compile_one(control.replace(sig,"kernel void probe("),indirect=True)
        save(root,key,raw)
        hashes[key]=digest(raw)
    return hashes
