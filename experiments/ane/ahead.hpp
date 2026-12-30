// Experimental tile pipeline. A single producer runs on the calling thread between commit and wait.
// The consumer is the existing Metal per-head normalization on the following tile.
#pragma once
#include "runtime.hpp"
#include <QuartzCore/CABase.h>

struct Ahead {
#ifdef AIOS_FANOUT
#include "fanout.inc"
#else
    static constexpr unsigned N=256,D=1024,H=2048;
    static constexpr unsigned gather=0,rms=9,products[]={10},widths[]={H};
#endif
    using Input=array<__fp16,D*N>;
    using Output=array<__fp16,H*N>;
    using Weights=array<__fp16,D*H>;
    unique_ptr<Surface<Input>> in;
    unique_ptr<Surface<Output>> out;
    unique_ptr<Input> x=make_unique<Input>();
    unique_ptr<Output> y=make_unique<Output>();
    Buffer slots[2];
    id model=nil,request=nil;
    const unsigned char* constants;
    unsigned next=0,ready=0,issued=0,used=0,period=0;
#ifdef AIOS_FANOUT
    unsigned consumed=0;
#endif
#ifdef AIOS_PAIR_REQUEST
    Buffer branch[3];
    const vector<unsigned>* pending=nullptr;
    bool prepared=false;
    unsigned read=0;
#endif
    bool serial=false;
    double eval=0,overlap=0,host=0;

    float bf(size_t off,size_t i) const {
        uint16_t v;
        memcpy(&v,constants+off+2*i,2);
        return bit_cast<float>(uint32_t(v)<<16);
    }

    Ahead(Buffer data,const filesystem::path& root,Buffer a,Buffer b):
          slots{a,b},constants(static_cast<const unsigned char*>(data.contents)){
        static_assert(tileRows==N && pp::calls[gather].n==N*D);
        auto weights=make_unique<Weights>();
        size_t cursor=0;
        for(unsigned k=0;k<size(products);k++){
            auto c=pp::calls[products[k]];
            check(c.n==N*widths[k] && cursor+widths[k]*D<=weights->size(),"projection extent");
            for(unsigned i=0;i<widths[k]*D;i++){
                float v=bf(c.off[1],i);
                (*weights)[cursor]=__fp16(v*8192);
                check(float((*weights)[cursor++])/8192==v,"projection weight range");
            }
        }
        check(cursor==weights->size(),"incomplete weights");
        model=prepare(*weights,[NSString stringWithUTF8String:(root/"ahead.mil").c_str()]);
        in=make_unique<Surface<Input>>();
        out=make_unique<Surface<Output>>();
        request=[NSClassFromString(@"_ANERequest") requestWithInputs:@[in->wrapper] inputIndices:@[@0]
            outputs:@[out->wrapper] outputIndices:@[@0] weightsBuffer:nil perfStats:nil procedureIndex:@0];
        require(request,@"ANE request");
    }
    ~Ahead(){
        NSError* err=nil;
        BOOL ok=[model unloadWithQoS:QOS_CLASS_DEFAULT error:&err];
        require(ok,@"ANE unload",err);
    }
    void reset(int route){
        check(!ready,"stale query");
        serial=route<0;
        period=route==0?0:16/abs(route);
        issued=used=0;
        eval=overlap=host=0;
    }
#ifdef AIOS_FANOUT
    Buffer consume(unsigned start,unsigned index){
#ifdef AIOS_PAIR_REQUEST
        if(prepared && start){
            check(start==(read+1)*N && read<3 && index==consumed,"branch order");
            Buffer result=branch[read];
            if(++consumed==size(products)){
                consumed=0;
                ++read;
            }
            return result;
        }
#endif
        if(!ready)return nil;
        check(ready==start && consumed==index,"projection order");
        if(++consumed==size(products)){
            consumed=ready=0;
            ++used;
        }
        return slots[(start/N)%2];
    }
#else
    Buffer consume(unsigned start){
        if(!ready)return nil;
        check(ready==start,"out-of-order query");
        ready=0;
        ++used;
        return slots[(start/N)%2];
    }
#endif
#ifdef AIOS_PAIR_REQUEST
    pair<double,double> produce(const vector<unsigned>& ids,unsigned pos,Buffer target){
#else
    void run(id<MTLCommandBuffer> cmd,const vector<unsigned>& ids,unsigned pos){
#endif
        check(!ready && pos>=N && pos+N<=ids.size(),"lookahead extent");
        // Only read constants, never the mutable GPU graph arena. Row lookup and
        // RMS use the same captured operands. FP16 conversion is under test.
        auto start=CACurrentMediaTime();
        auto norm=pp::calls[rms];
        float eps;
        memcpy(&eps,constants+norm.off[1],4);
        for(unsigned r=0;r<N;r++){
            float row[D],s=0;
            for(unsigned j=0;j<D;j++){
                row[j]=bf(pp::calls[gather].off[0],size_t(ids[pos+r])*D+j);
                s+=row[j]*row[j];
            }
            float scale=1.f/sqrtf(s/D+eps);
            for(unsigned j=0;j<D;j++)(*x)[j*N+r]=__fp16(bf(norm.off[2],j)*(row[j]*scale)/8);
        }
        in->transfer(*x,false);
        NSError* err=nil;
        auto t=CACurrentMediaTime();
        BOOL ok=[model evaluateWithQoS:QOS_CLASS_DEFAULT options:@{} request:request error:&err];
        auto u=CACurrentMediaTime();
        require(ok,@"ANE evaluation",err);
        out->transfer(*y,true);
#ifdef AIOS_PAIR_REQUEST
        auto dst=static_cast<float*>(target.contents);
#else
        auto dst=static_cast<float*>(slots[(pos/N)%2].contents);
#endif
        size_t base=0;
        for(unsigned width:widths){
            for(unsigned r=0;r<N;r++)for(unsigned j=0;j<width;j++){
                float value=float((*y)[base+j*N+r])/1024;
                check(isfinite(value),"invalid ANE projection");
                dst[base+r*width+j]=value;
            }
            base+=width*N;
        }
        host+=CACurrentMediaTime()-start;
#ifdef AIOS_PAIR_REQUEST
        return {t,u};
    }
    void run(id<MTLCommandBuffer> cmd,const vector<unsigned>& ids,unsigned pos){
        auto [t,u]=produce(ids,pos,slots[(pos/N)%2]);
#endif
        ready=pos;
        issued++;
        eval+=u-t;
        [cmd waitUntilCompleted];
        overlap+=max(0.,min(u,cmd.GPUEndTime)-max(t,cmd.GPUStartTime));
    }
    void finish(id<MTLCommandBuffer> cmd,const vector<unsigned>& ids){
        auto pos=next;
        next=0; // decode never schedules ahead
#ifdef AIOS_PAIR_REQUEST
        if(!pos && pending){
            // Only the first decode submission of A may consume pending work.
            check(!period && !prepared && pending->size()==4*N,"pending request");
            pair<double,double> intervals[3];
            for(unsigned i=0;i<3;i++)
                intervals[i]=produce(*pending,(i+1)*N,branch[i]);
            pending=nullptr;
            [cmd waitUntilCompleted];
            double active=0,covered=0;
            for(auto [t,u]:intervals){
                active+=u-t;
                covered+=max(0.,min(u,cmd.GPUEndTime)-max(t,cmd.GPUStartTime));
            }
            fprintf(stderr,"branch 3 %.6f %.6f %.6f\n",host*1e3,active*1e3,covered*1e3);
            host=0;
            return;
        }
#endif
        bool issue=period && pos && pos+N<=ids.size() && !((pos/N+1)%period);
        if(serial || !issue)[cmd waitUntilCompleted];
        if(issue)run(cmd,ids,pos);
    }
    void report(){
        check(issued==used && !ready,"unconsumed projection");
        fprintf(stderr,"ahead %u %u %.6f %.6f %.6f\n",issued,used,host*1e3,eval*1e3,overlap*1e3);
    }
};
