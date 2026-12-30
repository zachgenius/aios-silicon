// Inside Worker::run. Verify a proposed prefix and one correction/bonus.
// Only the matched prefix plus that next target token survives a mismatch.
if(draft.route){
    auto ids=static_cast<unsigned*>(candidate.contents);
    unsigned accepted=0,offered=0,rows=0,rollbacks=0,groups=0;
    double rankMs=0;
#ifdef AIOS_TWO
    double groupMs=0;
#endif
#ifdef AIOS_WIDE
    windows=0;
#endif
    while(t->count<count) @autoreleasepool{
        unsigned j=t->count,length=min(3u,count-j-1);
#ifdef AIOS_LEARNED
        // Return short tails to ordinary autonomous GPU feedback for all arms.
        if(length<verifyRows-1)break;
        length=verifyRows-1;
#endif
        ids[0]=t->output[j-1];
        if(length){
            auto ts=batch::Clock::now();
#ifdef AIOS_POLICY
            if(draft.route==6){
                if(length!=verifyRows-1 || !draft.exact(prompt,t,ids+1))break;
            }else
#endif
#ifdef AIOS_LEARNED
            if(draft.route>=7)
                (draft.route==7?draft.arm:draft.ane)->predict(draftState,ids+1);
            else
#endif
            draft.propose(m,prompt,t,ids+1);
            rankMs+=batch::ms(ts,batch::Clock::now());
            offered+=length;
        }
#ifdef AIOS_TWO
        auto beginGroup=batch::Clock::now();
#endif
        auto cmd=[queue commandBuffer];
        auto e=beginEncoder(cmd);
#ifdef AIOS_WIDE
        bool batched=length==verifyRows-1 && draft.route!=5;
        if(batched)verifyWindow(e,n+j-1);
        else
#endif
        for(unsigned q=0;q<=length;q++){
            unsigned next[2]={q,n+j+q-1};
            [e setComputePipelineState:feed];
            [e setBuffer:candidate offset:0 atIndex:0];
            [e setBuffer:data offset:inputs[0].off atIndex:1];
            [e setBuffer:data offset:inputs[1].off atIndex:2];
            [e setBytes:next length:sizeof(next) atIndex:3];
            [e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            encode(e,next[1],1,true,tiled);
        }
        finish(cmd,e);
#ifdef AIOS_TWO
        groupMs+=batch::ms(beginGroup,batch::Clock::now());
#endif
        check(t->count==j+length+1,"verifier count");
#ifdef AIOS_WIDE
        if(batched && getenv("AIOS_AUDIT_FOUR"))auditWindow(n+j-1,j,t,finish,beginEncoder);
#endif
        unsigned kept=0;
        while(kept<length && t->output[j+kept]==ids[kept+1])kept++;
        // Causal attention reads only through this step. Any rejected KV
        // suffix is overwritten at its original positions before consumption.
        t->count=j+kept+1;
        accepted+=kept;
        rows+=length+1;
        groups++;
        rollbacks+=kept<length;
        check(rows<=4*(count-1) && groups+accepted==t->count-1,"work limit");
#ifdef AIOS_LEARNED
        draftState=reinterpret_cast<const float*>(m+calls[size(calls)-1].off[0]+kept*rowBytes);
        truncateEOS();
#endif
        // Route four gives up on the first mismatch. Leave the validated
        // prefix on the tape and finish with ordinary autonomous feedback.
        if((draft.route==4 || draft.route==6) && rollbacks)break;
    }
#ifdef AIOS_WIDE
    fprintf(stderr,"windows %u audit %d\n",windows,int(getenv("AIOS_AUDIT_FOUR")!=nullptr));
#endif
#ifdef AIOS_TWO
    fprintf(stderr,"verify_ms %.7f\n",groupMs);
#endif
    fprintf(stderr,"draft %u %u %u %u %u %u %.6f\n",draft.route,groups,offered,accepted,rows,rollbacks,rankMs);
}
