// One independent, model-free search per thread. Absolute visit deadlines
// let early returns transfer unused work back to the enclosing subtree.
#include <metal_stdlib>
using namespace metal;

struct Job {
    uint a[5], target, flags, cap;
    uint used, leaves, pruned, answer, path[62];
};

struct Edge { uint node, depth, sum, end; };

kernel void reserve_search(device Job* jobs [[buffer(0)]], uint index [[thread_position_in_grid]]) {
    device Job& j=jobs[index];
    Edge stack[6];
    stack[0]=Edge{1,0,0,j.cap};
    uint n=1;
    while (n) {
        Edge e=stack[--n];
        uint h=5-e.depth;
        if (e.depth) {
            if (j.used+h+1>e.end) continue;
            j.path[j.used++]=e.node;
            if (!h) {
                ++j.leaves;
                if (e.sum==j.target) { j.answer=e.node; return; }
                continue;
            }
        }
        uint suffix=0;
        for (uint i=e.depth;i<5;++i) suffix+=j.a[i];
        if (e.depth && (j.flags&2) && (e.sum>j.target || e.sum+suffix<j.target)) {
            ++j.pruned;
            continue;
        }
        uint available=e.end-j.used;
        uint hold=((j.flags&1) && available>=2*h && available<(2u<<h)-2) ? h : 0;
        uint first=2*j.target>2*e.sum+suffix;
        for (uint k=0;k<2;++k) {
            uint bit=k ? first : 1-first;
            stack[n++]=Edge{2*e.node+bit,e.depth+1,e.sum+bit*j.a[e.depth],e.end-(k?hold:0)};
        }
    }
}
