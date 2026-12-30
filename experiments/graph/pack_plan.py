"""Identify immutable FP32 inputs that can share a single packed activation tile."""
from ir import check


def packing(g,codes,width):
    # -1 means no packing. Otherwise identify the call that populates scratch.
    # Closed lifetimes are verified by memory.layout. Compare graph values,
    # never physical offsets, which may be recycled after a value's last use.
    plan=[]
    previous=None
    for j,((kind,args,out,_),(op,m,k)) in enumerate(zip(g.calls,codes,strict=True)):
        if op!=5 or k%32:
            plan.append(-1)
            continue
        check(kind=="linear" and len(args)==2 and args[0].dtype=="float32"
              and args[0].count==width*k and args[1].shape==(m,k)
              and out.count==width*m,"incompatible activation packing")
        key=(args[0],width,k)
        if key!=previous:
            producer=j
            previous=key
        plan.append(producer)
    return plan


def write_packing(path,g,codes,width):
    plan=packing(g,codes,width)
    cut=max(i for i,c in enumerate(codes) if c[0]==1)+1
    for end in (len(plan),cut):
        active=[j for j in range(end) if plan[j]>=0]
        reused=[j for j in active if plan[j]!=j]
        print("packing calls",end,"eligible",len(active),"reused",len(reused),
              "FP32 bytes saved per direction",sum(width*codes[j][2]*4 for j in reused))
    path.write_text("constexpr int packSource[]={"+",".join(map(str,plan))+"};\n")
