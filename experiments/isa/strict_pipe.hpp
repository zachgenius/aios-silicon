static Pipe strictPipe(id<MTLDevice> d,const filesystem::path& root,const string& name,unsigned group,bool indirect=false){
    auto url=[&](const char* ext){
        return [NSURL fileURLWithPath:[NSString stringWithUTF8String:(root/(name+ext)).c_str()]];
    };
    NSError* err=nil;
    auto lib=[d newLibraryWithURL:url(".metallib") error:&err];
    check(lib,"missing library");
    auto cfg=[MTLBinaryArchiveDescriptor new];
    cfg.url=url(".archive");
    auto arc=[d newBinaryArchiveWithDescriptor:cfg error:&err];
    check(arc,"missing archive");
    auto desc=[MTLComputePipelineDescriptor new];
#ifdef AIOS_REUSE
    if(name.starts_with("step") || name.starts_with("nativestep"))
        desc.supportIndirectCommandBuffers=YES;
#endif
    if(indirect)desc.supportIndirectCommandBuffers=YES;
    desc.computeFunction=[lib newFunctionWithName:@"probe"];
    check(desc.computeFunction,"missing entry");
    desc.binaryArchives=@[arc];
    auto p=[d newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                         reflection:nil error:&err];
    if(!p)fprintf(stderr,"strict failure %s\n",name.c_str());
    check(p && (!indirect || p.supportIndirectCommandBuffers) && p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=group,"strict pipeline");
    return p;
}
