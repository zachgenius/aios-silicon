#include <metal_stdlib>
using namespace metal;

// Fixed FP32 layout shared with tiny::Weights. One 64-thread group owns one request.
// Only lane indices 0..7 perform attention, one per head, for this reference path.
struct Weights {
    float embed[512][64], pre_attn[5][64];
    float q[5][64][64], k[5][32][64], v[5][32][64], out[5][64][64];
    float pre_ffn[5][64], gate[5][172][64], down[5][64][172], up[5][172][64];
    float final_norm[64];
};
static_assert(sizeof(Weights) == 260032*4, "unexpected model layout");

struct Cache { float k[512][32], v[512][32]; };
inline float product(device const float *a, threadgroup const float *b, int n=64) {
    float s = 0;
    for (int j=0;j<n;++j) s += a[j]*b[j];
    return s;
}
inline void norm(threadgroup const float *x, device const float *gain,
                 threadgroup float *dst, uint i) {
    float sum = 0;
    for (int j=0;j<64;++j) sum += x[j]*x[j];
    dst[i] = (x[i]*rsqrt(sum/64 + 1e-5f))*gain[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
inline float rotary(threadgroup const float *v, uint i, uint pos) {
    float angle = pos / pow(10000.f, float((i & 6u))/8.f);
    return cos(angle)*v[i] + ((i & 1u) ? 1.f : -1.f)*sin(angle)*v[i^1u];
}

struct Scratch {
    float x[64], in[64], q[64], k[32], query[64], attn[64], ff[172];
    float scores[8][512], next[512];
};

// The checkpoint owns rows [0,prefix). Swap two equally sized suffix ranges
// when addressing branch 1. RoPE and causal attention always use logical time.
struct Path { uint prefix, span, swap; };
inline uint physical(Path path,uint t) {
    if (!path.swap || t<path.prefix || t>=path.prefix+2*path.span) return t;
    return t<path.prefix+path.span ? t+path.span : t-path.span;
}

inline void forward(device const Weights& w, device Cache *cache, threadgroup Scratch& buf,
                    uint token, uint pos, uint i, Path path) {
    buf.x[i] = w.embed[token][i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int l=0; l<5; ++l) {
        norm(buf.x,w.pre_attn[l],buf.in,i);
        buf.q[i] = product(w.q[l][i],buf.in);
        if (i<32) {
            buf.k[i] = product(w.k[l][i],buf.in);
            cache[l].v[physical(path,pos)][i] = product(w.v[l][i],buf.in);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf.query[i] = rotary(buf.q,i,pos);
        if (i<32) cache[l].k[physical(path,pos)][i] = rotary(buf.k,i,pos);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (i<8) {
            uint offset = (i/2)*8;
            float peak = -INFINITY, mass = 0;
            for (uint t=0; t<=pos; ++t) {
                float score = product(&cache[l].k[physical(path,t)][offset], &buf.query[i*8], 8)/sqrt(8.f);
                buf.scores[i][t]=score;
                peak = max(peak,score);
            }
            for (uint t=0; t<=pos; ++t) {
                buf.scores[i][t] = exp(buf.scores[i][t]-peak);
                mass += buf.scores[i][t];
            }
            for (int j=0;j<8;++j) {
                float v = 0;
                for (uint t=0;t<=pos;++t) v += buf.scores[i][t]/mass * cache[l].v[physical(path,t)][offset+j];
                buf.attn[i*8+j] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf.x[i] += product(w.out[l][i],buf.attn);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        norm(buf.x,w.pre_ffn[l],buf.in,i);
        for (uint j=i;j<172;j+=64) {
            float gate = product(w.gate[l][j],buf.in);
            buf.ff[j] = product(w.up[l][j],buf.in) * (gate/(1.f+exp(-gate)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf.x[i] += product(w.down[l][i],buf.ff,172);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void projectHead(device const Weights& w, threadgroup Scratch& buf, uint i,
                        device float *logits, uint outIndex, bool capture) {
    norm(buf.x,w.final_norm,buf.in,i);
    for (uint j=i;j<512;j+=64) {
        buf.next[j] = product(w.embed[j],buf.in);
        if (capture) logits[outIndex*512+j] = buf.next[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// first and end bound generated IDs, independent of prompt length. Reentry
// consumes the last choice on device, with the KV cache already at that position.
struct Window { uint promptLen, first, end, limit, stopEnabled; };
struct Progress { uint produced, reason; }; // 0 continue, 1 stop token, 2 budget

kernel void decode(device const Weights& w [[buffer(0)]],
                   device Cache *cache [[buffer(1)]],
                   device float *logits [[buffer(2)]],
                   device uint *tokens [[buffer(3)]],
                   constant Window& req [[buffer(4)]],
                   device const uint *prompt [[buffer(5)]],
                   device Progress& status [[buffer(6)]],
                   uint i [[thread_index_in_threadgroup]]) {
    threadgroup Scratch buf;
    threadgroup uint token, done;
    const uint prefix = req.promptLen - 1;
    const uint startPos = req.first ? prefix + req.first : 0;
    const uint endPos = prefix + req.end;
    if (i==0) {
        token = req.first ? tokens[req.first-1] : prompt[0];
        done = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pos=startPos; pos<endPos; ++pos) {
        forward(w,cache,buf,token,pos,i,Path{0,0,0});
        if (pos < prefix) {
            if (i==0) token = prompt[pos+1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        const uint outIndex = pos - prefix;
        projectHead(w,buf,i,logits,outIndex,true);
        if (i==0) {
            uint best=0;
            for (uint j=1;j<512;++j) if (buf.next[j]>buf.next[best]) best=j;
            token = best;
            tokens[outIndex] = best;
            const uint produced = outIndex + 1;
            done = req.stopEnabled && (best==1 || best==2) ? 1 : (produced==req.limit ? 2 : 0);
            if (done || produced==req.end) {
                status.produced = produced;
                status.reason = done;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (done) break;
    }
}

// Fixed two-way plan. Both trajectories live in one KV arena and run serially
// inside this group. Host and shader layouts are checked in fork.hpp.
struct ForkPlan {
    uint version, prefix, horizon, extra, budget, rows, evaluations, seeds[2];
    uint prompt[512];
};
struct ForkOutput {
    uint winner, greedy, count[2], continued, evaluations, reused;
    float scores[2];
    uint ids[2][32], tail[512], mask;
};
static_assert(sizeof(ForkPlan)==521*4 && sizeof(ForkOutput)==586*4,"fork ABI");

inline bool terminal(uint id) { return id==1 || id==2; }
inline uint argmaxID(threadgroup const float* v) {
    uint best=0;
    for (uint j=1;j<512;++j) if (v[j]>v[best]) best=j;
    return best;
}
inline float logProbability(threadgroup const float *v,uint id,uint best) {
    float sum=0;
    for (uint j=0;j<512;++j) sum+=exp(v[j]-v[best]);
    return (v[id]-v[best])-log(sum);
}

struct Fact { uint op, object, from, to; };
struct Facts { uint count, query; Fact events[16]; };
static_assert(sizeof(Facts)==66*4,"facts ABI");

// Assume a proposed final owner, then undo events in reverse order.
// Zero means unconstrained. Check sender consistency even on other objects.
inline bool consistent(constant Facts& facts,uint proposal) {
    uint owner[4]={0,0,0,0};
    owner[facts.query]=proposal;
    for (uint n=facts.count;n>0;--n) {
        Fact e=facts.events[n-1];
        if (e.op==2) { // Exchanges are their own inverse.
            for (uint j=0;j<4;++j) {
                if (owner[j]==e.from) owner[j]=e.to;
                else if (owner[j]==e.to) owner[j]=e.from;
            }
        } else {
            uint required=e.op==0 ? e.from : e.to;
            if (owner[e.object] && owner[e.object]!=required) return false;
            owner[e.object]=e.op==0 ? 0u : e.from;
        }
    }
    return true;
}

kernel void fork_two(device const Weights& w [[buffer(0)]],
                     device Cache *cache [[buffer(1)]],
                     device float *trace [[buffer(2)]],
                     device ForkOutput& out [[buffer(3)]],
                     constant ForkPlan& plan [[buffer(4)]],
                     constant uint& mode [[buffer(5)]],
                     constant Facts& facts [[buffer(6)]],
                     uint i [[thread_index_in_threadgroup]]) {
    threadgroup Scratch buf;
    threadgroup uint token, winner, last[2];
    threadgroup float score[2];
    uint calls=0;
    const uint span=plan.horizon-1;
    const uint capture=mode&1u;
    const bool repeat=(mode&2u)!=0;
    for (uint b=0;b<2;++b) {
        // The benchmark control deliberately rebuilds the same prefix rows.
        // Both modes evaluate each candidate seed probability exactly once.
        if (b==0 || repeat) {
            for (uint t=0;t<plan.prefix;++t) {
                forward(w,cache,buf,plan.prompt[t],t,i,Path{0,0,0});
                if (capture || t+1==plan.prefix) projectHead(w,buf,i,trace,calls,capture);
                ++calls;
            }
            if (i==0) {
                uint best=argmaxID(buf.next);
                score[b]=logProbability(buf.next,plan.seeds[b],best);
                if (!repeat) score[1]=logProbability(buf.next,plan.seeds[1],best);
                if (b==0) out.greedy=uint(buf.next[plan.seeds[1]]>buf.next[plan.seeds[0]]);
            }
        }
        if (i==0) {
            token=plan.seeds[b];
            out.ids[b][0]=token;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n=1;
        while (n<plan.horizon && !terminal(token)) {
            forward(w,cache,buf,token,plan.prefix+n-1,i,Path{plan.prefix,span,b});
            projectHead(w,buf,i,trace,calls++,capture);
            if (i==0) {
                token=argmaxID(buf.next);
                score[b]+=logProbability(buf.next,token,token);
                out.ids[b][n]=token;
            }
            ++n;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (i==0) {
            score[b]/=float(n);
            out.scores[b]=score[b];
            out.count[b]=n;
            last[b]=token;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    if (i==0) {
        uint mask=3;
        if (facts.count) {
            mask=0;
            for (uint b=0;b<2;++b)
                if (consistent(facts,plan.seeds[b])) mask|=1u<<b;
        }
        out.mask=mask;
        winner=mask==0 ? 2u : mask==3 ? uint(score[1]>score[0]) : mask-1;
        token=mask ? last[winner] : 2u; // No eligible branch, skip the tail.

        out.winner=winner;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // A nonterminal winner always filled its span. The next logical rows map
    // to the released sibling range first, then to unused space in the arena.
    uint n=0;
    while (n<plan.extra && !terminal(token)) {
        forward(w,cache,buf,token,plan.prefix+span+n,i,Path{plan.prefix,span,winner});
        projectHead(w,buf,i,trace,calls++,capture);
        if (i==0) {
            token=argmaxID(buf.next);
            out.tail[n]=token;
        }
        ++n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i==0) {
        out.continued=n;
        out.evaluations=calls;
        out.reused=min(n,span);
    }
}

// E18. Vertex numbers are independent of the word IDs used for inference.
// E19 policies 4..6 share a finish constraint. One bit per vertex.
struct Route {
    uint ids[8], edges[8], finish, budget, policy;
};
struct SearchOutput {
    uint status, visits, checks, pops, calls, steps, answer[8];
    uchar history[4352];
};
static_assert(sizeof(Route)==19*4 && sizeof(SearchOutput)==14*4+4352,"route ABI");

struct SearchStack {
    uint path[8], pending[8], depth, used, fresh, status, visits, checks, pops, calls;
    uint valid, steps, scored[8];
    float logits[8][8];
};

inline uint eligible(constant Route& r,uint available,uint depth) {
    if (r.policy<4) return available;
    uint last=1u<<r.finish;
    return available & (depth==7 ? last : ~last);
}

inline uint rankMove(constant Route& r,uint used,uint d,uint v) {
    if (r.policy!=1 && r.policy!=4 && r.policy!=6) return 0;
    uint degree=popcount(eligible(r,r.edges[v] & ~used,d+1));
    return degree ? degree : 9u;
}

// A fresh hybrid frame needs one head projection iff any rank is tied.
// Scores survive sibling visits so a tie lower in the order is still resolved.
inline bool needsHead(constant Route& r,uint mask,uint used,uint d) {
    if (r.policy==2) return true;
    if (r.policy==5) return popcount(mask)>1;
    if (r.policy!=6) return false;
    uint seen=0;
    for (uint v=0;v<8;++v) if (mask&(1u<<v)) {
        uint bit=1u<<rankMove(r,used,d,v);
        if (seen&bit) return true;
        seen|=bit;
    }
    return false;
}

kernel void search_route(device const Weights& w [[buffer(0)]],
                         device Cache* cache [[buffer(1)]],
                         constant Route& r [[buffer(2)]],
                         device SearchOutput& out [[buffer(3)]],
                         device float* trace [[buffer(4)]],
                         constant uint& capture [[buffer(5)]],
                         uint i [[thread_index_in_threadgroup]]) {
    threadgroup Scratch buf;
    threadgroup SearchStack s;
    if (i==0) {
        s.depth=s.used=s.status=s.visits=s.checks=s.pops=s.calls=0;
        s.valid=s.steps=0;
        s.pending[0]=eligible(r,255,0);
        s.fresh=1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    while (!s.status) {
        // Each ancestor retains both its pending choices and their scores.
        // A sibling overwrites the first stale KV row. Attention ends there.
        uint d=s.depth;
        bool score=s.fresh && needsHead(r,s.pending[d],s.used,d);
        if (score) {
            // A symbolic descent may have skipped several KV rows. Rebuild
            // the missing suffix only. No head projection on catch-up rows.
            for (uint pos=s.valid;pos<=d;++pos) {
                uint token=pos==0 ? 1u : r.ids[s.path[pos-1]];
                forward(w,cache,buf,token,pos,i,Path{0,0,0});
            }
            projectHead(w,buf,i,trace,s.calls,capture);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i==0) {
            if (s.fresh) s.scored[d]=uint(score);
            if (score) {
                for (uint v=0;v<8;++v) s.logits[d][v]=buf.next[r.ids[v]];
                ++s.calls;
                s.steps+=d+1-s.valid;
                s.valid=d+1;
            }
            uint choice=0, bestRank=10;
            float best=-INFINITY;
            for (uint v=0;v<8;++v) if (s.pending[d] & (1u<<v)) {
                uint rank=rankMove(r,s.used,d,v);
                float logit=s.scored[d] ? s.logits[d][v] : 0.f;
                if (rank<bestRank || (rank==bestRank && logit>best)) {
                    bestRank=rank; best=logit; choice=v;
                }
            }
            uint bit=1u<<choice;
            s.pending[d]&=~bit;
            s.path[d]=choice;
            s.used|=bit;
            out.history[s.visits++]=(d<<3)|choice;
            s.depth=d+1;
            if (s.depth==8) {
                ++s.checks;
                if (choice==r.finish) {
                    s.status=1;
                    for (uint j=0;j<8;++j) out.answer[j]=s.path[j];
                }
            } else s.pending[s.depth]=eligible(r,r.edges[choice] & ~s.used,s.depth);
            s.fresh=1;
            // Unwind rejected leaves and spent frames before testing the cap.
            while (!s.status && (s.depth==8 || !s.pending[s.depth])) {
                if (!s.depth) { s.status=3; break; }
                --s.depth;
                s.valid=min(s.valid,s.depth+1);
                s.used&=~(1u<<s.path[s.depth]);
                ++s.pops;
                s.fresh=0;
            }
            if (!s.status && s.visits==r.budget) s.status=2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    if (i==0) {
        out.status=s.status;
        out.visits=s.visits;
        out.checks=s.checks;
        out.pops=s.pops;
        out.calls=s.calls;
        out.steps=s.steps;
    }
}
