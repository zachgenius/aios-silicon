#pragma once
// Four request records, each with its own scratch, score row and KV bank.
// Execute contiguous live lanes together. A completed lane is never revisited.
static_assert(promptWidth==4 && promptStride==batchStride &&
              scoreOffset+3*batchStride+scoreBytes<=dataBytes);
extern "C" void infer_batch(Request* requests,unsigned char* arena){
    constexpr uint vocab=outputs[0].n/4;
    bool live[4];
    for(uint i=0;i<4;i++){
        Request& r=requests[i];
        r.status=0;
        if(!r.n || r.n>maxPrompt || !r.limit || r.limit>maxOutput ||
           r.n+r.limit-1>contextLimit || r.count)r.status=1;
        else for(uint j=0;j<r.n;j++)if(r.ids[j]>=vocab)r.status=2;
        live[i]=!r.status;
    }
    for(uint pos=0;pos<contextLimit;pos++){
        bool any=false;
        for(uint first=0;first<4;){
            if(!live[first]){first++;continue;}
            any=true;
            uint end=first;
            bool score=false;
            while(end<4 && live[end]){
                auto& r=requests[end];
                auto lane=arena+end*batchStride;
                uint token=pos<r.n?r.ids[pos]:r.output[r.count-1];
                *reinterpret_cast<long*>(lane+inputs[0].off)=token;
                *reinterpret_cast<long*>(lane+inputs[1].off)=pos;
                auto mask=reinterpret_cast<float*>(lane+inputs[2].off);
                for(uint i=0;i<contextLimit;i++)mask[i]=i<=pos?0.f:-__FLT_MAX__;
                score|=pos+1>=r.n;
                end++;
            }
            uint error=0;
            batch_step(arena,&error,first,end-first,score);
            for(uint j=first;j<end;j++){
                auto& r=requests[j];
                if(error){r.status=3;live[j]=false;continue;}
                if(pos+1<r.n)continue;
                auto scores=reinterpret_cast<float*>(arena+j*batchStride+scoreOffset);
                uint best=0;
                for(uint i=0;i<vocab;i++){
                    if(!__builtin_isfinite(scores[i])){r.status=4;live[j]=false;break;}
                    if(scores[i]>scores[best])best=i;
                }
                if(live[j]){
                    r.output[r.count++]=best;
                    live[j]=best!=r.eos && r.count<r.limit;
                }
            }
            first=end;
        }
        if(!any)break;
    }
}
