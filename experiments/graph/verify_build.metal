// @setup
(device const Tape* t [[buffer(0)]],device long* ids [[buffer(1)]],
 device Offer* p [[buffer(2)]],device atomic_uint* err [[buffer(5)]],
 uint i [[thread_position_in_grid]]) {
    if(!t->count || t->count+verifyWidth>t->limit || t->seen+verifyWidth-1>64){bad(err);return;}
    if(!i){ids[0]=t->output[t->count-1];return;}
    uint slot=t->count+i-1;
    if(p->causal){
        // Most recent longest suffix match, repeated with its observed
        // period. Without a match, predict the last committed token.
        uint n=t->n+t->count, best=0, period=1;
        for(uint d=1;d<n;d++){
            uint k=0;
            while(k<n-d){
                uint a=n-1-k,b=a-d;
                uint x=a<t->n?t->prompt[a]:t->output[a-t->n];
                uint y=b<t->n?t->prompt[b]:t->output[b-t->n];
                if(x!=y)break;
                k++;
            }
            if(k>best){best=k;period=d;}
        }
        uint index=n-period+(i-1)%period;
        uint id=index<t->n?t->prompt[index]:t->output[index-t->n];
        p->guess[slot]=id;
        p->issued[3*(t->seen-1)+i-1]=id;
        ids[i*tokenPitch]=id;
    }else ids[i*tokenPitch]=p->guess[slot];
}

// @chooseRows
(device const float* rows [[buffer(0)]],device const Tape* t [[buffer(1)]],
 device Offer* p [[buffer(2)]],device atomic_uint* err [[buffer(5)]],
 uint i [[thread_index_in_threadgroup]],uint g [[threadgroup_position_in_grid]]) {
    device const float* scores=rows+g*rowPitch;
    /*GREEDY*/
    if(i==0)p->pick[g]=ids[0];
}

// @commitRows
(device Tape* t [[buffer(0)]],device Offer* p [[buffer(1)]],device uint2* ranges [[buffer(2)]],
 device long* token [[buffer(3)]],device atomic_uint* err [[buffer(5)]]) {
    uint start=t->seen-1, base=t->count;
    if(!base || base+verifyWidth>t->limit || start+verifyWidth>64 || start!=t->enabled){bad(err);return;}
    uint k=0;
    for(uint r=0;r<verifyWidth;r++){
        uint id=p->pick[r];
        t->output[base+r]=id;
        k++;
        if(id==t->eos || r+1==verifyWidth || id!=p->guess[base+r])break;
    }
    p->take=k;
    p->latest=(start&1)+k;
    p->path[start]=k;
    t->count=base+k;
    t->seen=start+k;
    if(t->count<t->limit && t->output[t->count-1]!=t->eos){
        *token=t->output[t->count-1];
        t->commands=t->limit-t->count>=verifyWidth?groupCommands:scalarCommands;
        ranges[t->seen-1]=uint2(0,t->commands);
        t->seen++;
    }
    t->enabled=t->seen-1;
}

// @recover
(device uint4* state [[buffer(0)]],device const Offer* p [[buffer(1)]],
 device const Tape* t [[buffer(2)]],device const uint4* rows [[buffer(3)]],
 device uint4* out [[buffer(4)]],device atomic_uint* err [[buffer(5)]],
 uint i [[thread_position_in_grid]]) {
    uint last=p->latest;
    if(!last || last>verifyWidth+1 || !p->take || p->take>verifyWidth){bad(err);return;}
    // Each thread owns one offset across all banks. Read both before writing.
    if(i<words){
        uint4 now=state[last*words+i], prev=state[(last-1)*words+i];
        state[(last&1)*words+i]=now;
        state[((last-1)&1)*words+i]=prev;
    }
    if(i<classes/4 && (t->count==t->limit || t->output[t->count-1]==t->eos))
        out[i]=rows[(p->take-1)*(rowPitch/4)+i];
}
