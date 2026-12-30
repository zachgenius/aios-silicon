// Layer-zero harness only. Nonexistent PLE tables are never linked or used.
#define Q4_BLOCK
extern const unsigned long long sizes[16],offsets[16],multipliers[3];
#include "../q4/target.mm"
#include "source_block.hpp"

static double compare(const Vec& expected,const float* y) {
    double sum=0,err=0;
    for(size_t j=0;j<expected.size();++j) {
        double a=expected[j],b=y[j];
        sum+=a*a;
        err+=(a-b)*(a-b);
    }
    need(sum>0 && isfinite(err),"invalid comparison");
    return sqrt(err/sum);
}

int main() {
    @autoreleasepool {
        try {
            Mapping image("build/aot/block/block.bf16");
            Model m(image);
            need(!m.neural && !m.group && !m.speculative,"standalone only");
            vector<float> first;
            for(int test=0;test<2;++test) {
                m.reset();
                SourceBlock cpu;
                for(int pos=0;pos<(test?1:3);++pos) @autoreleasepool {
                    Vec x(8192);
                    for(int i=0;i<8192;++i) {
                        float value=cos(.011*(i+7*pos))*.07+sin(.037*(i%2048+pos*11))*.12;
                        x[i]=m.residual.ptr()[i]=value;
                    }
                    auto ref=cpu.step(x);
                    auto cmd=[m.queue commandBuffer];
                    m.enc=[cmd computeCommandEncoder];
                    need(m.enc!=nil,"no encoder");
                    m.mix("blk.0.hc_attn_");
                    m.linear("blk.0.",0);
                    m.dispatch("inject4",8192,{m.residual,m.lo,m.block});
                    m.mix("blk.0.hc_ffn_");
                    m.ffn("blk.0.");
                    m.dispatch("inject4",8192,{m.residual,m.lo,m.block});
                    m.finish(cmd);
                    ++m.pos;
                    auto ids=reinterpret_cast<const unsigned*>(m.ids.ptr());
                    auto error=compare(ref,m.residual.ptr());
                    auto state=compare(cpu.state,m.state.at(8192*3).ptr());
                    cout<<"step="<<pos<<" residual_rel="<<error<<" state_rel="<<state<<" ids=";
                    for(int i=0;i<8;++i) cout<<" "<<ids[i];
                    cout<<endl;
                    need(equal(cpu.route.begin(),cpu.route.end(),ids),"route mismatch");
                    need(error<.0001 && state<.0001,"block mismatch");
                    if(pos==0) {
                        if(test) need(!memcmp(first.data(),m.residual.ptr(),8192*4),"reset");
                        else first.assign(m.residual.ptr(),m.residual.ptr()+8192);
                    }
                }
            }
            cout<<"PASS Qwen4 original layer 0, recurrence, 8/256 experts, reset"<<endl;
            return 0;
        } catch (const exception& e) { cerr<<e.what()<<endl; return 1; }
    }
}
