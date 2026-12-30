#include <metal_stdlib>
using namespace metal;

// Must match replay.hpp and reason.hpp. Only the controller writes ranges.
struct Request { uint pos, prefix, limit, count, reason, capture, ids[128]; };
struct Event { uint child, scored; float zero, one; };
struct State {
    uint a[5], target, cap, levels, commands;
    uint node, depth, second, visits, scores, leaves, restores, stop;
    uint first[5], base;
    Event events[62];
};

uint value(device const State& s,uint node,uint depth) {
    uint total=0;
    for (uint i=0;i<depth;++i) total+=s.a[i]*((node>>(depth-1-i))&1u);
    return total;
}

// Each dispatch visits one child. A zero execution range skips the transformer
// on a restored frame or in a model-free subtree. Stop leaves future ranges zero.
kernel void visit(device State& s [[buffer(0)]],device Request& t [[buffer(1)]],
                  device const float* logits [[buffer(2)]],device uint2* ranges [[buffer(3)]],
                  constant uint& slot [[buffer(4)]]) {
    if (s.stop) return;
    uint d=s.depth;
    if (d>=5 || slot!=s.visits || slot>=s.cap || t.prefix+5>128) { s.stop=4; return; }
    bool score=!s.second && d<s.levels;
    uint bit=0;
    float z=0,o=0;
    if (s.second) {
        bit=1-s.first[d];
    } else {
        if (score) {
            if (t.pos!=t.prefix+d) { s.stop=4; return; }
            z=logits[s.base]; o=logits[s.base+1];
            if (!isfinite(z) || !isfinite(o)) { s.stop=4; return; }
            bit=o>z;
            ++s.scores;
        } else {
            int remaining=0;
            for (uint i=d+1;i<5;++i) remaining+=int(s.a[i]);
            int delta=2*(int(s.target)-int(value(s,s.node,d)))-remaining;
            bit=abs(delta-2*int(s.a[d]))<abs(delta);
        }
        s.first[d]=bit;
    }
    s.second=0;
    s.node=2*s.node+bit;
    s.depth=++d;
    s.events[slot].child=s.node;
    s.events[slot].scored=uint(score);
    s.events[slot].zero=z;
    s.events[slot].one=o;
    ++s.visits;
    t.ids[t.prefix+d-1]=15+bit;
    if (d==5) {
        ++s.leaves;
        if (value(s,s.node,5)==s.target) { s.stop=1; return; }
        while (d) {
            uint last=s.node&1u;
            s.node>>=1;
            --d;
            if (last==s.first[d]) { s.second=1; ++s.restores; break; }
        }
        if (!s.second) { s.stop=3; return; }
        s.depth=d;
    }
    if (s.visits==s.cap) { s.stop=2; return; }
    // KV rows through the parent are immutable. The next sibling overwrites
    // the first discarded row before attention can read it.
    if (!s.second && d<s.levels) {
        t.pos=t.prefix+d-1;
        ranges[slot+1]=uint2(0,s.commands);
    }
}
