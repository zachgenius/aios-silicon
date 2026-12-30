#include <metal_stdlib>
using namespace metal;

// The host pre-encodes at most two model slots. Each score instruction
// publishes only its own indirect ranges, suspends, and resumes on GPU.
kernel void interpret_ranges(constant Image& p [[buffer(0)]],device State* states [[buffer(1)]],
                      device const float* logits [[buffer(2)]],constant ReplayLimits& cfg [[buffer(3)]],
                      uint index [[thread_position_in_grid]]) {
    device State& s=states[index];
    if (s.status!=Running || s.waiting!=cfg.phase) return;
    device uint* r=s.reg;
    if (s.waiting) {
        Instruction call=p.code[s.pc-1];
        for (uint k=0;k<4;++k) {
            float v=logits[s.args[call.c+k]];
            if (!isfinite(v)) s.status=Numeric;
            r[call.a+k]=as_type<uint>(v);
            s.scores[4*call.b+k]=as_type<uint>(v);
        }
        s.waiting=0;
    }
    while (s.status==Running) {
        if (s.pc>=p.length) { s.status=ProgramCounter; break; }
        if (s.steps>=p.steps) { s.status=Fuel; break; }
        Instruction ins=p.code[s.pc++];
        ++s.steps;
        uint a=ins.a,b=ins.b,c=ins.c;
        switch (ins.op) {
        case op_li: r[a]=b; break;
        case op_mov: r[a]=r[b]; break;
        case op_add: r[a]=r[b]+r[c]; break;
        case op_mul: r[a]=r[b]*r[c]; break;
        case op_sub: r[a]=r[b]-r[c]; break;
        case op_gt: r[a]=uint(r[b]>r[c]); break;
        case op_eq: r[a]=uint(r[b]==r[c]); break;
        case op_input:
        case op_get: {
            uint at=r[b];
            if (at>=(ins.op==op_input?p.inputs:32u)) s.status=Bounds;
            else if (ins.op==op_input) r[a]=s.args[at];
            else r[a]=r[at];
            break;
        }
        case op_jump: s.pc=a; break;
        case op_jz: if (r[a]==0) s.pc=b; break;
        case op_fork:
            if (s.depth>=p.depth) { s.status=Stack; break; }
            s.stack[s.depth].pc=a;
            for (uint k=0;k<32;++k) s.stack[s.depth].reg[k]=r[k];
            ++s.depth;
            s.peak=max(s.peak,s.depth);
            break;
        case op_back:
            if (!s.depth) { s.status=Done; break; }
            --s.depth;
            ++s.backs;
            s.pc=s.stack[s.depth].pc;
            for (uint k=0;k<32;++k) r[k]=s.stack[s.depth].reg[k];
            break;
        case op_emit:
            if (s.count>=p.outputs) s.status=Output;
            else s.out[s.count++]=r[a];
            break;
        case op_halt: s.status=Done; break;
        case op_fits: r[a]=uint(b>=s.nextSlot && s.forwards+s.lens[b]<=s.budget); break;
        case op_score:
            if (b<s.nextSlot) { s.status=CallOrder; break; }
            if (s.forwards+s.lens[b]>s.budget) { s.status=Allowance; break; }
            s.ranges[b*4+1]=cfg.prefix;
            s.ranges[b*4+3]=cfg.score;
            s.forwards+=s.lens[b];
            s.mask|=1u<<b;
            s.waiting=b+1;
            s.nextSlot=b+1;
            return;
        case op_fadd: case op_fgt: {
            float x=as_type<float>(r[b]),y=as_type<float>(r[c]);
            if (!isfinite(x) || !isfinite(y)) { s.status=Numeric; break; }
            if (ins.op==op_fgt) r[a]=uint(x>y);
            else if (isfinite(x+y)) r[a]=as_type<uint>(x+y);
            else s.status=Numeric;
            break;
        }
        default: s.status=ProgramCounter; break;
        }
    }
    if (s.status!=Done) s.count=0;
}
