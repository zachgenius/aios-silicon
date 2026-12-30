"""E406. Parallel argmax over vocabulary shards, then one reduction per live row."""
from pathlib import Path
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_meter_link import ROOT,digest,link,proof,check
sys.path.append(str(Path(__file__).resolve().parents[1]/"isa"))


def shader(pitch,final):
    tape=Path(__file__).with_name("replay.hpp").read_text().split('R"MSL(',1)[1].split("kernel void choose")[0]
    common=tape+"""
struct Result {Tape tape; float score;};
struct Best {float value; uint id;};
kernel void probe(device float* scores [[buffer(0)]], device Result* results [[buffer(1)]],
    device atomic_uint* err [[buffer(2)]], device uint* done [[buffer(3)]],
    device Best* partial [[buffer(4)]], uint g [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]]){
    constexpr uint parts=128, pitch=PITCH;
    uint row=ROW;
    if(done[row])return;
    device Tape* t=&results[row].tape;
    scores+=row*pitch;
    partial+=row*parts;
    Best best={-INFINITY,0xffffffffu};
    """.replace("PITCH",str(pitch//4)).replace("ROW","g" if final else "g/parts")
    scan="""
    for(uint j=(g%parts)*128+i;j<t->vocabSize;j+=parts*128){
        float x=scores[j];
        if(!isfinite(x))atomic_store_explicit(err,1u,memory_order_relaxed);
        if(x>best.value)best={x,j};
    }
    """
    reduce="""
    threadgroup Best candidates[128];
    candidates[i]=best;
    for(uint s=64;s;s/=2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(i<s){
            Best x=candidates[i+s];
            if(x.value>best.value || (x.value==best.value && x.id<best.id))best=x;
            candidates[i]=best;
        }
    }
    if(i==0){
    """
    finish="""
        uint j=t->count;
        if(j>=t->limit || j>=64 || best.id>=t->vocabSize){
            atomic_store_explicit(err,1u,memory_order_relaxed);return;
        }
        t->output[j]=best.id;
        t->count=j+1;
        if(best.id==t->eos || j+1==t->limit)done[row]=1;
        else{
            *reinterpret_cast<device long*>(scores)=long(best.id);
            t->enabled++;
            t->seen++;
        }
    """
    return common+("best=partial[i];" if final else scan)+reduce+(
        finish if final else "partial[g%parts]=best;")+"}}"


if __name__=="__main__":
    from causal_pack import compile_one,save
    print("width",proof())
    pitch=int(re.search(r"pitch=(\d+),",(ROOT/"depth.inc").read_text())[1])
    hashes={}
    for j in (0,1):
        name=f"branch_pick{j}"
        save(ROOT,name,compile_one(shader(pitch,j),indirect=True))
        hashes[name]=digest(ROOT/(name+".archive"))
    print("pitch",pitch,"archives",hashes)
    for dump in (False,True):
        link(ROOT,scheduled=True,tile=True,sequence=True,step=True,fork=True,rank=True,
             sibling="branch_width",audit=dump,dump=dump,branch_pick=hashes)
    print("PASS linked parallel selection")
