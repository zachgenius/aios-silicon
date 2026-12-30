// Shared by the diagnostic compiler and the source-free worker.
    template<class Compile> void bindGroups(Compile compile){
        for(unsigned j=0;j<size(calls);j++)if(!decodeOps[j].op){
            auto c=calls[j];
            auto i=c.kernel;
            if(stepNative[i]){
                if(!linear[2][i])for(unsigned n=2;n<=8;n++)
                    linear[n][i]=compile([NSString stringWithFormat:@"w%u_%u",n,i]);
            }else{
                unsigned m=mask(c);
                if(!ordinary[i][m])ordinary[i][m]=compile([NSString stringWithFormat:@"s%u_%u",i,m]);
            }
        }
        put=compile(@"putRows");attention=compile(@"attendRows");groupMerge=compile(@"mergeRows");
    }
    static unsigned mask(const Call& c){
        unsigned m=0;
        check(c.count<=3,"operand count");
        for(unsigned k=0;k<c.count;k++)if(c.off[k]>=weights)m|=1u<<k;
        return m;
    }
    void group(Encoder e,unsigned pos,unsigned n,bool grid,bool prefill=false,bool last=false){
        static constexpr unsigned end=[]{
            unsigned after=0;
            for(unsigned i=0;i<size(decodeOps);i++)if(decodeOps[i].op==1)after=i+1;
            return after;
        }();
        static_assert(end>0 && end<size(calls) && calls[size(calls)-1].off[4]==outputs[0].off);
        Direct d{*this,e,{heads,kv,dim,span,pos,1,pos+1,0,16,partialStride},1};
        d.bind(5,error);
        auto dispatch=[&](Pipe p,unsigned threads){
            [e setComputePipelineState:p];
            [e dispatchThreads:MTLSizeMake(threads,n,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        };
        for(unsigned j=0;j<size(calls);j++){
            auto& c=calls[j];
            auto a=decodeOps[j];
            if(prefill && j==end && !last)return;
            if(prefill && j+1==size(calls)){
                check(last && !a.op && c.count==2 && stepNative[c.kernel] && c.off[1]<weights,"head");
                d.ordinary<2>(step[c.kernel],c.threads,c.off[0]+(n-1)*stride,c.off[1],0,c.off[4]);
                d.choose(c.off[4]);
                return;
            }
            if(!a.op && linear[n][c.kernel]){
                d.bind(0,data,c.off[0]);d.bind(1,data,c.off[1]);d.bind(4,data,c.off[4]);
                d.dispatch(linear[n][c.kernel],c.threads);
                continue;
            }
            if(grid){
                switch(a.op){
                case 0:
                    for(unsigned k=0;k<c.count;k++)d.bind(k,data,c.off[k]);
                    d.bind(4,data,c.off[4]);dispatch(ordinary[c.kernel][mask(c)],c.threads);
                    break;
                case 1:
                    d.params();d.bind(0,data,c.off[1]);d.bind(1,data,calls[j+1].off[1]);
                    d.bind(2,cache[a.x]);d.bind(4,cache[decodeOps[j+1].x]);
                    dispatch(put,kv*dim);
                    break;
                case 2:
                    d.params();d.bind(0,data,c.off[0]);d.bind(1,cache[a.x]);d.bind(2,cache[decodeOps[j+2].x]);
                    d.bind(4,scratch);d.bind(6,data,calls[j+1].off[1]);
                    dispatch(attention,kv*((pos+n+15)/16)*32);
                    d.bind(0,scratch);d.bind(4,data,calls[j+2].off[4]);dispatch(groupMerge,heads*32*32);
                    break;
                default:check(false,"effect");
                }
            }else for(unsigned r=0;r<n;r++){
                auto at=[r](size_t off){return off<weights?off:off+r*stride;};
                d.z.start=pos+r;d.z.n=pos+r+1;
                switch(a.op){
                case 0:
                    for(unsigned k=0;k<c.count;k++)d.bind(k,data,at(c.off[k]));
                    d.bind(4,data,at(c.off[4]));d.dispatch(step[c.kernel],c.threads);
                    break;
                case 1:
                    d.pair(a.x,at(c.off[1]),decodeOps[j+1].x,at(calls[j+1].off[1]));
                    break;
                case 2:
                    d.attend<false>(at(c.off[0]),a.x,decodeOps[j+2].x,
                                    at(calls[j+1].off[1]),at(calls[j+2].off[4]));
                    break;
                default:check(false,"effect");
                }
            }
            if(a.op==1)j++;
            else if(a.op==2)j+=2;
        }
        for(unsigned r=0;r<n;r++)d.choose(outputs[0].off+r*stride);
    }
