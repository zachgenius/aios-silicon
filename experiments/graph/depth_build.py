"""E400. Compile grouped feedback with two private banks and per-row EOS."""
from pathlib import Path

from ir import check
from sibling_build import main


def guard(shader,n):
    # All indices are branch-major. A SIMD reduction must stay in a
    # single branch, including when some rows have already reached EOS.
    check(n>0 and ("simd_" not in shader or n%32==0),"row boundary")
    tag=" [[thread_position_in_grid]]){"
    head,sep,body=shader.partition(tag)
    check(sep and head.endswith(("uint gid","uint i")) and "buffer(9)" not in head,
          "grid argument")
    coord=head.split()[-1]
    head=head.removesuffix("uint "+coord)
    return (head+"device const uint* done [[buffer(9)]],uint "+coord+tag+
            f"if(done[{coord}/{n}u])return;{{"+body+"}")


def selector():
    # Keep the exact E398 reduction including its tie rule. Scores and
    # next input share a slot, so finish every device read before writing.
    raw=Path(__file__).with_name("replay.hpp").read_text().split('R"MSL(',1)[1]
    tape,op=raw.split("kernel void choose",1)
    tape=tape[tape.index("struct Tape"):]
    start="if(t->seen<t->n) return;"
    end="if(i==0 && t->count<t->limit)"
    check(start in op and end in op,"chooser body")
    reduce=op.split(start,1)[1].split(end,1)[0]
    src="""(device float* scores [[buffer(0)]],device Tape* t [[buffer(1)]],
            device atomic_uint* err [[buffer(2)]],device uint* done [[buffer(3)]],
            uint i [[thread_index_in_threadgroup]]) {
        if(*done)return;
    """+reduce+"""
        threadgroup_barrier(mem_flags::mem_device);
        if(i==0){
            uint j=t->count;
            if(j>=t->limit || j>=64){bad(err);return;}
            t->output[j]=ids[0];
            t->count=j+1;
            if(ids[0]==t->eos || j+1==t->limit){
                *done=1;
            }else{
                *reinterpret_cast<device long*>(scores)=long(ids[0]);
                t->enabled++;
                t->seen++;
            }
        }
    }"""
    return tape,src


if __name__=="__main__":
    main(depth=(guard,selector))
