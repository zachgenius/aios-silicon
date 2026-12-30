// E242. Only used by the separate, instrumented build of the linked worker.
// The command buffer and all resources stay the same across pass boundaries.
#pragma once
#include <array>
struct TileMeter {
    static constexpr unsigned limit=16, stride=512;
    // Each timestamp buffer on this M3 Max is limited to 32 KiB.
    static constexpr unsigned perBuffer=4;
    id<MTLCounterSampleBuffer> samples[limit/perBuffer]={};
    id<MTLCommandBuffer> command;
    Encoder current;
    double msPerTick=0;
    string mode;
    unsigned tiles=0,index=0,request=0,band=0;
    struct Tile {
        double gpu;
        vector<char> phase;
    };
    array<Tile,limit> log;

    void start(id<MTLDevice> device,unsigned n,unsigned group){
        check(n && n<=limit*tileRows && !(n%tileRows) && group==1,"full tile probe");
        if(!samples[0]){
            mode=getenv("AIOS_METER")?getenv("AIOS_METER"):"";
            check(mode=="whole" || mode=="all" || mode=="band" || mode=="detail" || mode=="block" ||
                  mode=="attention","meter mode");
            check([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary],"GPU stage counters");
            auto d=[MTLCounterSampleBufferDescriptor new];
            for(id<MTLCounterSet> set in device.counterSets)
                if([set.name isEqual:MTLCommonCounterSetTimestamp]) d.counterSet=set;
            check(d.counterSet,"timestamp set");
            d.storageMode=MTLStorageModeShared;
            d.sampleCount=2*stride*perBuffer;
            NSError* error=nil;
            for(auto& buf:samples){
                buf=[device newCounterSampleBufferWithDescriptor:d error:&error];
                if(error)NSLog(@"%@",error);
                check(buf,"counter storage");
            }
            MTLTimestamp cpu,a,b;
            auto start=batch::Clock::now();
            [device sampleTimestamps:&cpu gpuTimestamp:&a];
            [NSThread sleepForTimeInterval:0.1];
            [device sampleTimestamps:&cpu gpuTimestamp:&b];
            check(b>a,"GPU clock");
            msPerTick=batch::ms(start,batch::Clock::now())/(b-a);
            check(isfinite(msPerTick) && msPerTick>0,"tick");
            fprintf(stderr,"calibration ns %.9f\n",msPerTick*1e6);
        }
        index=0;
        tiles=n/tileRows;
        band=(request+6)%7; // Request zero warms up. Sweep all bands from request one.
        for(auto& tile:log)tile.phase.clear();
    }

    Encoder open(id<MTLCommandBuffer> c){
        if(index==tiles)return [c computeCommandEncoder];
        command=c;
        current=nil;
        return nil; // The first generated boundary opens and binds the first pass.
    }
    unsigned activeLayer=0;
    void enter(Encoder __strong& e,Buffer error,char kind,unsigned layer){
        check(index<tiles && layer<=28 && command,"counter state");
        activeLayer=layer;
        char phase=(mode=="detail" && kind=='P')?'K':kind;
        if(kind=='D')phase='P';
        if(mode=="whole")phase='U';
        else if(mode=="attention" && kind!='A')phase='U';
        else if(mode=="band" || mode=="detail" || mode=="block"){
            if(layer==28)phase='H';
            else if(layer/4!=band)phase='U';
            else if(mode=="block")phase='B';
        }
        auto& list=log[index].phase;
        if(!list.empty() && list.back()==phase)return;
        [current endEncoding];
        check(list.size()<stride,"counter overflow");
        unsigned slot=2*((index%perBuffer)*stride+list.size());
        auto pass=[MTLComputePassDescriptor computePassDescriptor];
        auto a=pass.sampleBufferAttachments[0];
        a.sampleBuffer=samples[index/perBuffer];
        a.startOfEncoderSampleIndex=slot;
        a.endOfEncoderSampleIndex=slot+1;
        current=[command computeCommandEncoderWithDescriptor:pass];
        check(current,"counter encoder");
        [current setBuffer:error offset:0 atIndex:5];
        e=current;
        list.push_back(phase);
    }
    bool split(Encoder __strong& e,Buffer error,char kind){
        if(mode!="detail" || activeLayer/4!=band || index==tiles)return false;
        enter(e,error,kind,activeLayer);
        return true;
    }
    void complete(double gpu){
        if(index==tiles)return;
        check(current && !log[index].phase.empty() && gpu>0,"missing stage");
        log[index++].gpu=gpu;
        current=nil;
        command=nil;
    }
    void report(){
        check(index==tiles,"tile coverage");
        for(unsigned j=0;j<tiles;j++){
            const auto& t=log[j];
            size_t n=t.phase.size();
            auto data=[samples[j/perBuffer] resolveCounterRange:NSMakeRange(2*(j%perBuffer)*stride,2*n)];
            check(data.length==2*n*sizeof(MTLCounterResultTimestamp),"resolve counters");
            auto s=static_cast<const MTLCounterResultTimestamp*>(data.bytes);
            uint64_t first=s[0].timestamp,last=first;
            array<double,128> sums{};
            double total=0;
            for(unsigned i=0;i<n;i++){
                auto a=s[2*i].timestamp,b=s[2*i+1].timestamp;
                check(a && a>=last && b>=a && b!=MTLCounterErrorValue,"nonserial interval");
                double ms=(b-a)*msPerTick;
                sums[unsigned(t.phase[i])]+=ms;
                total+=ms;
                last=b;
            }
            double span=(last-first)*msPerTick;
            check(total>0 && total<=span+.001 && span<=t.gpu*1.02,"stage timestamps");
            fprintf(stderr,"tile %u %u %u %zu %.6f %.6f %.6f",request,band,j,n,t.gpu,span,total);
            for(char k:string("PARHUBKM"))fprintf(stderr," %.6f",sums[unsigned(k)]);
            fputc('\n',stderr);
        }
        request++;
    }
};
