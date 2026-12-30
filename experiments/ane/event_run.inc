// Inside shared(). All work in this probe uses a fresh process. No result from
// a timed out chain is consumed or returned to an inference caller.
{
    constexpr unsigned count=6;
    Surface<Matrix> otherIn,otherOut;
    Buffer ins[]={input,buffer(otherIn.ref)},outs[]={output,buffer(otherOut.ref)};
    Buffer src[count],dest[count],tmp[2];
    auto serialExpected=vector<vector<unsigned char>>(count);
    auto gpuExpected=vector<vector<unsigned char>>(count);
    for(auto& v:tmp)v=w.allocate(bytes);
    auto device=w.device;
    auto encode=[&](id<MTLCommandBuffer> cmd,auto block){
        auto e=[cmd computeCommandEncoder];
        Worker::Direct d{w,e,{heads,kv,dim,N,0,N,N,0,0,0},N};
        d.bind(5,w.error);block(d);[e endEncoding];
    };
    auto packInput=[&](auto& d,int i,int slot){
        d.bind(0,src[i]);d.bind(4,ins[slot]);d.dispatch(send,N*D);
    };
    auto combine=[&](auto& d,int i,int slot){
        d.bind(0,outs[slot]);d.bind(1,tmp[slot]);d.bind(4,dest[i]);d.dispatch(merge,N*D);
    };
    auto remainder=[&](auto& d,int i,int slot){
        x=src[i];partial(d);
        // The split down result is written to a separate slot by partial.
    };
    auto original=x;
    for(unsigned i=0;i<count;i++)@autoreleasepool{
        src[i]=w.allocate(bytes);dest[i]=w.allocate(bytes);
        for(unsigned r=0;r<N;r++)
            memcpy((float*)src[i].contents+r*D,(float*)original.contents+(r+i*31)%N*D,D*4);
        wait(submit([&](auto& d){d.ffn(src[i]);}));
        auto y=static_cast<unsigned char*>(w.data.contents)+pp::calls[32].off[4];
        gpuExpected[i].assign(y,y+bytes);
        if(i==0)check(!memcmp(y,read("metal.bin",bytes).contents,bytes),"control mismatch");
        wait(submit([&](auto& d){packInput(d,i,0);}));
        NSError* failure=nil;
        BOOL ok=[model evaluateWithQoS:QOS_CLASS_DEFAULT options:@{} request:req error:&failure];
        require(ok,@"synchronous reference",failure);
        partialTarget=tmp[0];
        wait(submit([&](auto& d){remainder(d,i,0);combine(d,i,0);}));
        auto pointer=static_cast<unsigned char*>(dest[i].contents);
        serialExpected[i].assign(pointer,pointer+bytes);
        if(i)check(serialExpected[i]!=serialExpected[i-1],"identical test data");
        else save("combined.bin",pointer);
    }
    if(getenv("AIOS_SERIAL_ONLY")){
        NSError* error=nil;
        BOOL ok=[model unloadWithQoS:QOS_CLASS_DEFAULT error:&error];require(ok,@"unload",error);
        puts("serial reference PASS");return;
    }
    // Confirm that the framework honors a real event before encoding a GPU wait.
    auto preflight=make_shared<EventJob>(device,a.wrapper,b.wrapper);
    preflight->fence.signaledValue=1;
    preflight->launch(model);
    for(int i=0;i<1000 && (!preflight->result->load() || preflight->fence.signaledValue!=2);i++)usleep(1000);
    fprintf(stderr,"preflight event=%llu completion=%d\n",preflight->fence.signaledValue,preflight->result->load());
    check(preflight->result->load()==1 && preflight->fence.signaledValue==2,"direct event ABI");
    auto test=[&](unsigned slots,int trial){
        auto start=Clock::now();
        auto cmd=[w.queue commandBuffer];
        auto jobs=make_shared<vector<shared_ptr<EventJob>>>();
        auto join=[&](int j){
            int s=j%slots;
            [cmd encodeWaitForEvent:jobs->at(j)->fence value:2];
            encode(cmd,[&](auto& d){combine(d,j,s);});
        };
        for(unsigned i=0;i<count;i++){
            if(!slots){encode(cmd,[&](auto& d){d.ffn(src[i]);});continue;}
            unsigned s=i%slots;
            if(i>=slots)join(i-slots);
            jobs->push_back(make_shared<EventJob>(device,s?otherIn.wrapper:a.wrapper,s?otherOut.wrapper:b.wrapper));
            encode(cmd,[&](auto& d){packInput(d,i,s);});
            [cmd encodeSignalEvent:jobs->back()->fence value:1];
            partialTarget=tmp[s];
            encode(cmd,[&](auto& d){remainder(d,i,s);});
        }
        if(slots)for(unsigned j=count-slots;j<count;j++)join(j);
        auto armed=make_shared<atomic<bool>>(true);
        if(slots)dispatch_after(dispatch_time(DISPATCH_TIME_NOW,1500*NSEC_PER_MSEC),
                 dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
            if(!armed->exchange(false))return;
            for(auto& j:*jobs)j->fence.signaledValue=2;
            fprintf(stderr,"event timeout: output discarded\n");_Exit(3);
        });
        // The ANE requests can wait on the unsignaled input fence. Only one
        // GPU commit and one final wait for all six products.
        for(auto& job:*jobs)job->launch(model);
        [cmd commit];double gpuTime=wait(cmd);
        for(auto& job:*jobs){
            for(int k=0;k<1000 && !job->result->load();k++)usleep(10);
            check(job->result->load()==1 && job->fence.signaledValue==2,"event completion");
        }
        check(armed->exchange(false),"retired");
        double wall=ms(start);
        if(slots){
            for(unsigned i=0;i<count;i++)check(!memcmp(serialExpected[i].data(),dest[i].contents,bytes),"stale output");
        }else check(!memcmp(gpuExpected.back().data(),(unsigned char*)w.data.contents+pp::calls[32].off[4],bytes),"GPU");
        check(!*static_cast<unsigned*>(w.error.contents),"device flag");
        if(trial>=0)printf("pipeline %d %u %.7f %.7f\n",trial,slots,wall,gpuTime);
    };
    for(int i=-1;i<(profile?1:9);i++)for(int j=0;j<3;j++)@autoreleasepool{test((i+1+j)%3,i);}
    NSError* error=nil;
    BOOL ok=[model unloadWithQoS:QOS_CLASS_DEFAULT error:&error];require(ok,@"unload",error);
    puts("event pipeline PASS");
    return;
}
