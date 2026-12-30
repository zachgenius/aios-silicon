// Compiled into the experimental workers only. Mutable scratch rows
// occupy spare prefill arena space. KV lives in the worker's separate buffers.
#ifdef AIOS_TWO
static constexpr unsigned verifyRows=2;
#else
static constexpr unsigned verifyRows=4;
#endif
static constexpr size_t rowBytes=stateBase-weights;
static_assert(weights+verifyRows*rowBytes<=batch::base && rowBytes%256==0);
Pipe multi[pipelines]={};
unsigned windows=0;
void loadMulti(const filesystem::path& root){
    NSError* err=nil;
    auto code=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:(root/"four.metal").c_str()]
                                       encoding:NSUTF8StringEncoding error:&err];
    check(code,"multi-row source");
    auto opts=[MTLCompileOptions new];
    opts.mathMode=MTLMathModeSafe;
    auto lib=[device newLibraryWithSource:code options:opts error:&err];
    if(!lib)NSLog(@"%@",err);
    check(lib,"multi library");
    for(unsigned i=0;i<pipelines;i++)if(stepNative[i]){
        auto fn=[lib newFunctionWithName:[NSString stringWithFormat:@"multi%u",i]];
        check(fn,"multi-row kernel");
        multi[i]=[device newComputePipelineStateWithFunction:fn error:&err];
        check(multi[i] && multi[i].threadExecutionWidth==32,"multi-row pipeline");
    }
}
void projectRows(Encoder e,const unsigned* positions){
    Direct d{*this,e,{heads,kv,dim,span,0,1,1,0,0,0},1};
    d.bind(5,error);
    for(unsigned j=0;j<size(calls);j++){
        auto& c=calls[j];
        if(!decodeOps[j].op && multi[c.kernel]){
            d.bind(0,data,c.off[0]);d.bind(1,data,c.off[1]);d.bind(4,data,c.off[4]);
            d.dispatch(multi[c.kernel],c.threads);
            continue;
        }
        for(unsigned r=0;r<verifyRows;r++){
            auto at=[r](size_t off){return off<weights?off:off+r*rowBytes;};
            d.z.start=positions[r];
            d.z.n=positions[r]+1;
#ifdef AIOS_DUAL
            d.bank=r?second:cache;
#endif
            switch(decodeOps[j].op){
            case 0:
                for(unsigned k=0;k<c.count;k++)d.bind(k,data,at(c.off[k]));
                d.bind(4,data,at(c.off[4]));d.dispatch(step[c.kernel],c.threads);
                break;
            case 1:
                d.pair(decodeOps[j].x,at(c.off[1]),decodeOps[j+1].x,at(calls[j+1].off[1]));
                break;
            case 2:
                // Each row reads only its own causal prefix.
                d.attend<false>(at(c.off[0]),decodeOps[j].x,decodeOps[j+2].x,
                                at(calls[j+1].off[1]),at(calls[j+2].off[4]));
                break;
            default:check(false,"unsupported multi-row op");
            }
        }
        if(decodeOps[j].op==1)j++;
        else if(decodeOps[j].op==2)j+=2;
    }
}
