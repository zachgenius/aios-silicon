#import <Metal/Metal.h>
#include <map>
#include <memory>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "protocol.hpp"
struct Tensor { unsigned w,h,n,kind; size_t offset,length; };
#include "layout.hpp"

using namespace std;
struct Mapping {
    char* data;
    size_t size;
    explicit Mapping(const char* path,const unsigned long long* identity=stamp) {
        int fd=open(path,O_RDONLY);
        struct stat st{};
        need(fd>=0 && !fstat(fd,&st),"model path");
        auto ns=[](timespec t){return t.tv_sec*1000000000ull+t.tv_nsec;};
        size=st.st_size;
        need(size==identity[0] && st.st_ino==identity[1] && ns(st.st_mtimespec)==identity[2] &&
             ns(st.st_ctimespec)==identity[3],"model changed, recompile");
        data=(char*)mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_PRIVATE,fd,0);
        close(fd);
        need(data!=MAP_FAILED,"mmap");
    }
    ~Mapping(){munmap(data,size);}
};

struct Buf {
    id<MTLBuffer> b=nil;
    size_t off=0;
    Buf at(size_t floats) const { return {b,off+floats*4}; }
    float* ptr() const { return (float*)((char*)b.contents+off); }
};
struct Config { unsigned x=0,y=0,z=0,w=0; };
#ifdef Q4_PROBE
#include "meter.hpp"
#define SECTION(name) if(meter && meter->mode) meter->section=name
#else
#define SECTION(name) ((void)0)
#endif
#include "replay.hpp"
#ifdef Q4_FLASH
#include "dflash.hpp"
#include "draft_reference.hpp"
#endif
struct Model {
    Replay replay;
    unsigned variant=0;
    Buf peers;
#ifdef Q4_WINDOWS
    Buf routes,partners;
    double gpuMs=0;
#endif
#ifdef Q4_FLASH
    unique_ptr<DFlash> df;
    unsigned width=0;
    static constexpr unsigned fastVerifier=63;
    bool checkedCPU=false;
    bool captureFeatures=false;
#endif
#ifdef Q4_PROBE
    OperatorMeter* meter=nullptr;
#endif
    id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[gpu newCommandQueue];
    id<MTLComputeCommandEncoder> enc;
    map<string,id<MTLComputePipelineState>> ps;
    map<string,Buf> weights;
    const char* bytes;
    static constexpr unsigned B=16;
    unsigned kernels=5, fusion=0;
    unsigned batch=1;
    bool profile=getenv("AIOS_Q4_PROFILE")!=nullptr;
    unsigned pos=0,prev=248044,older=248044;
    Buf residual,normed,lo,gates,x,mixed,block,proj,convOut,ba,deltaOut,att,
        router,ids,prob,ff,up,expert,sharedFF,sharedUp,sharedOut,sg,state,ple,logits;
    Buf alloc(size_t n) {
        auto b=[gpu newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
        need(b!=nil,"allocation");
        return {b};
    }
    explicit Model(const Mapping& f):bytes(f.data) {
        need(gpu && queue,"Metal required");
        NSError* err=nil;
        auto code=[NSString stringWithContentsOfFile:@"experiments/q4/target.metal"
                                          encoding:NSUTF8StringEncoding error:&err];
        need(code!=nil,"missing target.metal");
#ifdef Q4_CURVE
        auto extra=[NSString stringWithContentsOfFile:@"experiments/q4/curve.metal"
                                           encoding:NSUTF8StringEncoding error:&err];
        need(extra!=nil,"missing curve.metal");
        code=[code stringByAppendingString:extra];
#endif
        auto opts=[MTLCompileOptions new];
        opts.mathMode=MTLMathModeSafe;
#ifdef Q4_BLOCK
        opts.preprocessorMacros=@{@"SOURCE_HEAD_ORDER":@1};
#endif
        auto lib=[gpu newLibraryWithSource:code options:opts error:&err];
        if(!lib) NSLog(@"%@",err);
        need(lib!=nil,"shader compilation");
        for (NSString* name in lib.functionNames) {
            auto fn=[lib newFunctionWithName:name];
            id<MTLComputePipelineState> pipe;
            if(replay.enabled) {
                auto d=[MTLComputePipelineDescriptor new];
                d.computeFunction=fn;
                d.supportIndirectCommandBuffers=YES;
                pipe=[gpu newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&err];
            } else pipe=[gpu newComputePipelineStateWithFunction:fn error:&err];
            need(pipe && pipe.threadExecutionWidth==32,"pipeline");
            ps[name.UTF8String]=pipe;
        }
        neural=getenv("AIOS_Q4_MTP") && string(getenv("AIOS_Q4_MTP"))=="1";
        need(!neural || !speculative,"choose one drafter");
        // Bind the prediction block only for explicit MTP use. The 21.76 GB sparse n-gram table stays file-backed.
        size_t page=getpagesize();
        for(auto& [name,t]:tensors) {
            if((!neural && name.starts_with("blk.40.")) || name.starts_with("per_layer_") ||
               name=="token_embd.weight" || name.find("indexer.")!=string::npos) continue;
            size_t base=t.offset/page*page,skip=t.offset-base,len=(skip+t.length+page-1)/page*page;
            need(base+len<=((f.size+page-1)/page)*page && len<=gpu.maxBufferLength,"tensor range");
            auto b=[gpu newBufferWithBytesNoCopy:f.data+base length:len options:MTLResourceStorageModeShared deallocator:nil];
            need(b!=nil,"Metal tensor map");
            weights.emplace(name,Buf{b,skip});
        }
        residual=alloc(B*8192); normed=alloc(B*8192); lo=alloc(B*260); gates=alloc(B*8192);
        x=alloc(B*2048); mixed=alloc(B*8192); block=alloc(B*2048); proj=alloc(B*12288);
        convOut=alloc(B*8192); ba=alloc(B*64); deltaOut=alloc(B*4096); att=alloc(B*4096);
        router=alloc(B*256); ids=alloc(B*8); prob=alloc(B*8); ff=alloc(B*4096); up=alloc(B*4096);
        expert=alloc(B*16384); sharedFF=alloc(B*512); sharedUp=alloc(B*512); sharedOut=alloc(B*2048);
        sg=alloc(B*1); ple=alloc(B*2048); logits=alloc(V);
#ifndef Q4_BLOCK
        setupGPU(f);
#else
        need(!neural && !speculative && !replay.enabled && !getenv("AIOS_Q4_GROUP"),"original block only");
#endif
        need(!(group && (neural || speculative)),"choose one decode mode");
        if(group) logits=alloc(V*group);
        state=alloc(30*linearSize+10*kvSize+9*8192);
#ifdef Q4_FLASH
        need(!group && !neural && !speculative,"DFlash2 cannot combine with other modes");
        auto dir=getenv("Q4_DRAFT");
        need(dir,"Q4_DRAFT required");
        df=make_unique<DFlash>(*this,string(dir)+"/model.safetensors");
        auto value=getenv("AIOS_Q4_FLASH");
        string setting=value?value:"4";
        need(setting=="2" || setting=="4" || setting=="8" || setting=="auto","DFlash2 width");
        width=setting=="auto"?9:stoi(setting);
        auto verify=getenv("AIOS_Q4_VERIFY");
        string policy=verify?verify:"fast";
        need(policy=="reference" || policy=="fast","DFlash2 verifier");
        variant=policy=="fast"?fastVerifier:0;
        speculative=wide=defer=true;
#endif
        if(neural || speculative) allocateDraft();
        if(replay.enabled) replay.build(*this);
        fprintf(stderr,"AIOS Qwen4 target=40 GPU=%s C=%d kernels=%zu state=%lu\n",
                gpu.name.UTF8String,C,ps.size(),state.b.length);
    }
    static constexpr size_t linearSize=8192*3+32*128*128,kvSize=C*1024;
#ifdef Q4_LAB
    // Only the laboratory runner can precompute perfect proposals.
    map<pair<IDs,int>,IDs> continuations;
    unsigned guided=0,miss=0;
    void configure(unsigned mode) {
        guided=(mode>>8)&15;
        miss=(mode>>12)&15;
        wide=mode&(1u<<16);
        defer=mode&(1u<<17);
        need(guided<=8 && (!guided || rollback.b),"guided setup");
        fusion=(mode>>6)&3;
#ifdef Q4_FLASH
        width=(mode>>18)&15;
#ifdef Q4_CURVE
        if((mode>>22)==2){
            need(width==8,"curve width");
            variant=fastVerifier|64;
        }else
#endif
        {
        need((mode>>22)<=1 && (width || !(mode>>22)),"lab verifier");
        variant=(mode>>22)?fastVerifier:0;
        }
#endif
        mode&=63;
        need(group ? (mode==5 || (mode==37 && replay.program)) :
             (mode<24 && (mode<8 || hidden.b)),"lab flags");
        replay.enabled=mode==37;
        neural=(mode&8)!=0;
        speculative=(mode&16)!=0;
#ifdef Q4_FLASH

        need(width==0 || width==2 || width==4 || width==8 || width==9,"lab width");
        if(width) speculative=wide=defer=true;
#endif
        kernels=mode&7;
    }
#endif
    void reset() {
#ifdef Q4_FLASH
        df->cached=0; captureFeatures=width!=0;
#endif
        pos=draftPos=0; prev=older=248044;
        if(neural) memset(draftKV.ptr(),0,draftKV.b.length);
        memset(state.ptr(),0,state.b.length);
    }
    void dispatch(const char* name,unsigned count,initializer_list<Buf> args,Config p={},bool scan=false,unsigned height=0) {
#ifdef Q4_PROBE
        if(meter && meter->mode) enc=meter->bracket(enc,name);
#endif
        if((kernels&4) && !strcmp(name,"rms") && count==128 && p.x==2048 && p.y==1)
            name="rms2048";
        auto pipe=ps.at(name);
        if(replay.recording) {
            need(batch==1 && !height,"recorded batch");
            return replay.record(name,pipe,count,args,p);
        }
        [enc setComputePipelineState:pipe];
        unsigned index=0;
        for(auto b:args) {
            need(b.off<b.b.length,"buffer offset");
            [enc setBuffer:b.b offset:b.off atIndex:index++];
        }
        [enc setBytes:&p length:sizeof p atIndex:12];
        [enc dispatchThreads:MTLSizeMake(count,scan?1:(height?height:batch),1) threadsPerThreadgroup:MTLSizeMake(min(count,128u),1,1)];
    }
    Buf weight(const string& name) const { return weights.at(name+".weight"); }
    void mv(const string& name,Buf src,Buf dst,unsigned mode=0) {
        auto t=tensors.at(name+".weight");
        unsigned n=mode?8:1;
        need(t.n==(mode?256u:1u) && dst.off+4ull*batch*n*t.h<=dst.b.length &&
             src.off+4ull*batch*t.w*(mode==2?n:1)<=src.b.length,"matrix bounds");
#ifdef Q4_PROBE
        if(meter && meter->mode) {
            auto start=name.starts_with("blk.")?name.find('.',4)+1:0;
            meter->projection=name.substr(start)+"_"+to_string(t.kind);
        }
#endif
        // Flags 4, 8 and 16 select large projections, small shared
        // projections and the two mixer projections respectively.
        unsigned family=t.w==256 || t.w==8192 ? 16u :
                        (t.w==512 || t.h<=512 ? 8u : 4u);
#ifdef Q4_CURVE
        if(trial && batch>4 && batch<=8 && !mode && t.kind==8 && (variant&64) && (variant&family))
            dispatch("eight_q8",32*t.h,{weight(name),src,dst},{t.w,t.h,batch},true);
        else
#endif
        if(trial && batch>1 && !mode && t.kind==8 && (variant&family))
            dispatch("shared_q8",32*t.h,{weight(name),src,dst},{t.w,t.h,batch},false,(batch+3)/4);
        else if(trial && (variant&2) && mode && (t.kind==8 || t.kind==14))
            dispatch("expert_rows",32*t.h*n,{weight(name),src,dst,ids,peers},
                     {t.w,t.h,t.kind,mode|((variant&1)?4u:0u)});
        else if((kernels&1) && t.kind==8 && t.w==8192 && t.h==260 && !mode)
            dispatch("hc_down",32*t.h,{weight(name),src,dst});
        else if((kernels&2) && batch>1 && t.kind==8 && t.w==2048 && t.h==12288 && !mode)
            dispatch("qkv4",32*t.h,{weight(name),src,dst},{0,0,0,batch},false,(batch+3)/4);
        else dispatch("project",32*t.h*n,{weight(name),src,dst,ids},{t.w,t.h,t.kind,mode});
#ifdef Q4_PROBE
        if(meter && meter->mode) meter->projection.clear();
#endif
    }
    void mix(const string& prefix,bool last=false) {
        dispatch("rms",128,{residual,weight(prefix+"norm"),normed},{2048,1});
        mv(prefix+(last?"down":"down_inject"),normed,lo);
        dispatch("low",256,{lo});
        mv(prefix+"up",lo,gates);
        dispatch("mix4",2048,{normed,gates,x});
    }
    void embedding(const string& name,unsigned row,float* out) {
        auto t=tensors.at(name);
        need(t.kind==8 && row<t.h,"embedding bounds");
        auto b=bytes+t.offset+size_t(row)*(t.w/32)*34;
        for(unsigned j=0;j<t.w;j+=32,b+=34) {
            __fp16 d;
            memcpy(&d,b,2);
            for(unsigned k=0;k<32;++k) out[j+k]=float(d)*int8_t(b[2+k]);
        }
    }
    void inputs(unsigned id,unsigned slot) {
        auto row=residual.at(slot*8192).ptr();
        embedding("token_embd.weight",id,row);
        for(int k=1;k<4;++k) memcpy(row+2048*k,row,2048*4);
        auto key=multipliers[0]*id ^ multipliers[1]*prev;
        for(int j=0;j<16;++j) {
            if(j==8) key^=multipliers[2]*older;
            embedding("per_layer_token_embd.weight",offsets[j]+key%sizes[j],ple.ptr()+slot*2048+j*128);
        }
        older=id==248044?248044:prev; prev=id;
    }
    void ngram(const string& b) {
        mv(b+"ple_key",ple,proj);
        mv(b+"ple_value",ple,block);
        dispatch("rms",128,{proj,weight(b+"ple_norm_key"),normed},{2048,1});
        dispatch("rms",128,{residual,weight(b+"ple_norm_query"),gates},{2048,1});
        dispatch("ple_gate",128,{normed,gates,block,mixed});
        dispatch("rms",128,{mixed,weight(b+"ple_norm_conv"),normed},{2048,1});
        if(trial) dispatch("trial_ple",8192,{residual,mixed,normed,state.at(30*linearSize+10*kvSize),
                 weight(b+"ple_conv1d"),pleUpdates},{pos,batch},true);
        else dispatch("ple_add",8192,{residual,mixed,normed,state.at(30*linearSize+10*kvSize),
                 weight(b+"ple_conv1d")},{pos,batch},true);
    }
    void linear(const string& b,unsigned index) {
        Buf mem=state.at(index*linearSize);
        mv(b+"attn_qkv_gate",x,proj);
        mv(b+"ssm_beta_alpha",x,ba);
        if(trial) dispatch("trial_conv",8192,{proj,weight(b+"ssm_conv1d"),mem,convOut,
                     updates.at(index*recordSize)},{batch},true);
        else dispatch("conv",8192,{proj,weight(b+"ssm_conv1d"),mem,convOut},{batch},true);
        dispatch("unit_norm",32*32,{convOut});
        if(trial) dispatch("trial_delta",4096*32,{convOut,ba,weights.at(b+"ssm_a"),weights.at(b+"ssm_dt.bias"),
                  mem.at(8192*3),deltaOut,updates.at(index*recordSize)},{batch},true);
        else dispatch("delta",4096*32,{convOut,ba,weights.at(b+"ssm_a"),weights.at(b+"ssm_dt.bias"),
                  mem.at(8192*3),deltaOut},{batch},true);
        dispatch("rms",32*32,{deltaOut,weight(b+"ssm_norm"),att},{128});
        dispatch("gate_out",4096,{att,proj});
        mv(b+"ssm_out",att,block);
    }
    void attention(const string& b,unsigned index,bool mtp=false) {
        Buf k=mtp?draftKV:state.at(30*linearSize+index*kvSize),v=k.at(C*512);
        mv(b+"attn_q",x,proj);
        auto key=replay.recording?replay.key:k.at(pos*512);
        auto value=replay.recording?replay.value:v.at(pos*512);
        mv(b+"attn_k",x,key);
        mv(b+"attn_v",x,value);
        dispatch("rotate_qk",16*32,{proj,weight(b+"attn_q_norm")},{512,pos});
        dispatch("rotate_qk",2*32,{key,weight(b+"attn_k_norm")},{256,pos});
        if(replay.recording) dispatch("cache_one",512,{key,value,k,v},{pos});
        dispatch("attend",16*32,{proj,k,v,att},{pos});
        mv(b+"attn_output",att,block);
    }
    void ffn(const string& b) {
        mv(b+"ffn_gate_inp",x,router);
        mv(b+"ffn_gate_inp_shexp",x,sg);
        dispatch("route",32,{router,ids,prob});
        if(trial && (variant&1))
            dispatch("pair_routes",batch*8,{ids,peers},{batch*8},true);
        unsigned kind=fusion?tensors.at(b+"ffn_gate_exps.weight").kind:0;
        if((kind==14 && (fusion&1)) || (kind==8 && (fusion&2))) {
            need(tensors.at(b+"ffn_up_exps.weight").kind==kind,"expert pair");
            dispatch("routed_pair",4096*32,{weight(b+"ffn_gate_exps"),
                weight(b+"ffn_up_exps"),x,ff,ids},{kind});
        } else {
            mv(b+"ffn_gate_exps",x,ff,1);
            mv(b+"ffn_up_exps",x,up,1);
            dispatch("activate",4096,{ff,up});
        }
        mv(b+"ffn_down_exps",ff,expert,2);
        mv(b+"ffn_gate_shexp",x,sharedFF);
        mv(b+"ffn_up_shexp",x,sharedUp);
        dispatch("activate",512,{sharedFF,sharedUp});
        mv(b+"ffn_down_shexp",sharedFF,sharedOut);
        dispatch("combine",2048,{expert,sharedOut,prob,sg,block});
    }
    struct History { unsigned count,stop,prev,older,ids[64],prefix; };
    unsigned group=0;
    Buf history,shortlist,word,chunks[10];
    unsigned long long meta[35];
    History* h() const { return static_cast<History*>(history.b.contents); }
    void setupGPU(const Mapping& f) {
        auto setting=getenv("AIOS_Q4_GROUP");
        if(!setting) return;
        string value=setting;
        need(value=="1" || value=="4","group size");
        group=stoi(value);
        history=alloc(69); shortlist=alloc(1024*3);
        static_assert(sizeof(History)==69*4);
        auto bind=[&](size_t offset,size_t length)->Buf {
            size_t page=getpagesize(), base=offset/page*page, skip=offset-base;
            size_t bytes=(skip+length+page-1)/page*page;
            need(offset+length<=f.size && bytes<=gpu.maxBufferLength,"embedding bounds");
            auto b=[gpu newBufferWithBytesNoCopy:f.data+base length:bytes
                  options:MTLResourceStorageModeShared deallocator:nil];
            need(b!=nil,"embedding map");
            return {b,skip};
        };
        auto rows=tensors.at("per_layer_token_embd.weight");
        auto vocab=tensors.at("token_embd.weight");
        need(rows.kind==8 && rows.w==128 && rows.h==160003584 &&
             vocab.kind==8 && vocab.w==2048 && vocab.h>=V,"lookup layout");
        word=bind(vocab.offset,vocab.length);
        for(unsigned i=0;i<10;++i) {
            unsigned start=i<<24, count=min(1u<<24,rows.h-start);
            chunks[i]=bind(rows.offset+136ull*start,136ull*count);
        }
        copy_n(multipliers,3,meta); copy_n(offsets,16,meta+3); copy_n(sizes,16,meta+19);
        for(int i=0;i<16;++i) need(offsets[i]+sizes[i]<=rows.h,"head rows");
        fprintf(stderr,"E59 device feedback group=%u\n",group);
    }
    void selectToken() {
        dispatch("shortlist",32768,{logits,shortlist});
        dispatch("choose",32,{shortlist,history});
    }
    void feedback() {
        if(replay.recording) {
            dispatch("lookup",2048,{chunks[0],chunks[1],chunks[2],chunks[3],chunks[4],
                     chunks[5],chunks[6],chunks[7],chunks[8],chunks[9],word,replay.metadata,
                     history,residual,ple});
            return dispatch("advance_replay",1,{history,replay.params});
        }
        [enc setComputePipelineState:ps.at("lookup")];
        for(unsigned i=0;i<10;++i)
            [enc setBuffer:chunks[i].b offset:chunks[i].off atIndex:i];
        [enc setBuffer:word.b offset:word.off atIndex:10];
        [enc setBytes:meta length:sizeof(meta) atIndex:11];
        [enc setBuffer:history.b offset:0 atIndex:12];
        [enc setBuffer:residual.b offset:0 atIndex:13];
        [enc setBuffer:ple.b offset:0 atIndex:14];
        [enc dispatchThreads:MTLSizeMake(2048,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        dispatch("advance",1,{history});
    }
    void checkSelection() {
        need(group!=0,"selection requires GPU mode");
        auto test=[&](int id,bool faulty) {
            *h()={};
            fill_n(logits.ptr(),V,-5.f);
            logits.ptr()[id]=logits.ptr()[V-1]=1;
            if(faulty) logits.ptr()[11]=NAN;
            auto cmd=[queue commandBuffer];
            enc=[cmd computeCommandEncoder];
            selectToken(); selectToken();
            finish(cmd);
            if(faulty) need(h()->stop==2 && h()->count==0,"nonfinite");
            else {
                bool eos=id==248044 || id==248046;
                need(h()->stop==unsigned(eos) && h()->count==(eos?1u:2u) && h()->ids[0]==unsigned(id),"EOS or tie");
            }
        };
        test(248044,false); test(248046,false); test(37,false); test(1,true);
        if(replay.enabled) {
            // Prime the actual position and caches, force a terminal choice
            // mid-group, then run two already queued steps after that choice.
            for(unsigned eos:{248044u,248046u}) {
                reset();
                *h()={};
                h()->prefix=1;
                eval({42});
                auto prime=[queue commandBuffer];
                enc=[prime computeCommandEncoder];
                replay.declare(enc);
                [enc executeCommandsInBuffer:replay.program withRange:NSMakeRange(0,replay.count)];
                finish(prime);
                need(!h()->stop && h()->count==2,"replay prime");
                auto a=h()->ids[0], b=h()->ids[1];
                fill_n(logits.ptr(),V,-5.f);
                logits.ptr()[eos]=1;
                auto tail=[queue commandBuffer];
                enc=[tail computeCommandEncoder];
                replay.declare(enc);
                selectToken();
                for(int j=0;j<2;++j)
                    [enc executeCommandsInBuffer:replay.program withRange:NSMakeRange(0,replay.count)];
                finish(tail);
                need(h()->stop==1 && h()->count==3 && h()->ids[2]==eos &&
                     h()->ids[0]==a && h()->ids[1]==b,"replay EOS tail");
            }
            reset();
            *h()={};
            fprintf(stderr,"E63 PASS both forced EOS choices with two queued replay steps\n");
        }
        fprintf(stderr,"E59 GPU selection PASS EOS, tie, nonfinite and reset\n");
    }
    // The 41st block is a draft only. Pair target residual H[t] with token
    // t+1 and keep a separate attention cache for the accepted prefix.
    bool neural=false,wide=false,defer=false,trial=false;
    static constexpr size_t recordSize=8*18432;
    Buf updates,pleUpdates;
    void commitPrefix(unsigned start,unsigned n) {
        static_assert(linearSize==548864 && C==128);
        need(n && n<=8 && start+n<=C,"commit length");
        auto cmd=[queue commandBuffer];
        enc=[cmd computeCommandEncoder];
        need(enc!=nil,"commit encoder");
        dispatch("commit_prefix",30*131072,{state,updates,pleUpdates},{n,start},true);
        finish(cmd);
    }
    unsigned draftPos=0;
    Buf hidden,draftKV,emb,joined;
    void allocateDraft() {
        if(!defer) rollback=alloc(state.b.length/4);
        if(defer || getenv("AIOS_Q4_LAB_JOURNAL")) {
            peers=alloc(64);
            updates=alloc(30*recordSize);
            pleUpdates=alloc(8192*8);
        }
        logits=alloc(8*V);
        if(neural) {
            hidden=alloc(C*8192); draftKV=alloc(kvSize);
            emb=alloc(B*2048); joined=alloc(B*16384);
        }
    }
    int predict(const IDs& context) {
        need(context.size()==pos+1 && draftPos<pos,"MTP prefix");
        const unsigned end=pos;
        const string b="blk.40.",m=b+"nextn.";
        auto saved=residual;
        while(draftPos<end) @autoreleasepool {
            pos=draftPos;
            const unsigned n=min(B,end-pos);
            for(unsigned j=0;j<n;++j)
                embedding("token_embd.weight",context[pos+j+1],emb.at(j*2048).ptr());
            auto cmd=[queue commandBuffer];
            enc=[cmd computeCommandEncoder];
            need(enc!=nil,"MTP encoder");
            batch=n;
            dispatch("rms",32,{hidden.at(pos*8192),weight(m+"hnorm"),normed},{8192});
            dispatch("rms",32,{emb,weight(m+"enorm"),x},{2048});
            dispatch("mtp_join",8192,{normed,x,joined});
            batch=n*4;
            mv(m+"eh_proj",joined,residual);
            batch=n;
            mix(b+"hc_attn_");
            attention(b,0,true);
            dispatch("inject4",8192,{residual,lo,block});
            mix(b+"hc_ffn_");
            ffn(b);
            dispatch("inject4",8192,{residual,lo,block});
            draftPos+=n;
            if(draftPos==end) {
                batch=1;
                residual=saved.at((n-1)*8192);
                mix(m+"hc_head_",true);
                mv("output",x,logits);
                residual=saved;
            }
            finish(cmd);
        }
        pos=end;
        return greedy(logits.ptr());
    }

    bool speculative=getenv("AIOS_Q4_DRAFT") && string(getenv("AIOS_Q4_DRAFT"))=="1";
    Buf rollback;
    // Copy the continuation of the longest previous 2..8 token suffix.
    static IDs draft(const IDs& history,unsigned cap) {
        int n=int(history.size());
        for(int k=min(8,n-1);k>=2;--k) {
            for(int j=n-k-1;j>=0;--j) {
                if(!equal(history.end()-k,history.end(),history.begin()+j)) continue;
                auto start=history.begin()+j+k;
                return IDs(start,start+min<unsigned>(cap,n-j-k));
            }
        }
        return {};
    }
    bool speculate(const IDs& prompt,int limit,IDs& out,Clock::time_point& first,ofstream* file) {
        IDs context=prompt;
#ifdef Q4_LAB
        IDs known;
        if(guided) {
            auto& cached=continuations[{prompt,limit}];
            if(cached.empty()) {
                for(int i=0;i<limit;++i) {
                    int token=greedy(eval(i?IDs{cached.back()}:prompt));
                    cached.push_back(token);
                    if(token==248044 || token==248046) break;
                }
                reset();
            }
            known=cached;
        }
#endif
        auto emit=[&](const float* scores) {
            int next=greedy(scores);
            context.push_back(next); out.push_back(next);
            if(file) { file->write((const char*)scores,V*4); need(bool(*file),"capture"); }
            return next;
        };
        auto done=[&]() { return int(out.size())==limit || out.back()==248044 || out.back()==248046; };
#ifdef Q4_FLASH
        // Probe only inside this request. Never carry load or acceptance across clients.
        bool adaptive=width==9;
        unsigned active=adaptive?(limit>=6?2:0):width;
        captureFeatures=active!=0;
        double directMs=0;
        unsigned baseline=0,wins=0;
#endif
        emit(eval(prompt)); first=Clock::now();
        IDs pending{out.back()};
        unsigned proposed=0,accepted=0,rejected=0,calls=0;
#ifdef Q4_FLASH
        unsigned cycles=0;
        double predictionMs=0,verificationMs=0,commitMs=0;
#endif
        while(!done()) {
            ++calls;
#ifdef Q4_FLASH
            auto begin=Clock::now();
            size_t prior=out.size();
#endif
            // A previous rejection may require reapplying the verified prefix.
            IDs guesses;
            if(pending.size()==1 && out.size()+1<unsigned(limit)) {
#ifdef Q4_LAB
                if(guided) {
                    unsigned n=min<size_t>(guided-1,min<size_t>(known.size()-out.size(),limit-out.size()-1));
                    guesses.assign(known.begin()+out.size(),known.begin()+out.size()+n);
                    if(miss && n>=miss) guesses[miss-1]=(guesses[miss-1]+1)%V;
                } else
#endif
#ifdef Q4_FLASH
                if(width && (!active || (adaptive && baseline<2))) {
                    // Deliberately use the direct path, including on repetitive prompts.
                } else if(active) {
                    unsigned count=min<unsigned>(active-1,limit-out.size()-1);
                    auto t=Clock::now();
                    guesses=df->predict(*this,out.back(),count);
                    predictionMs+=ms(t,Clock::now());
                    ++cycles;
                    if(df->check && !checkedCPU && count==7) {
                        validateBlock(*df,*this,out.back(),count+1);
                        checkedCPU=true;
                    }
                } else
#endif
                if(neural) guesses={predict(context)};
                else guesses=draft(context,min<size_t>(3,limit-out.size()-1));
            }
            if(guesses.empty()) {
                emit(eval(pending));
#ifdef Q4_FLASH
                if(adaptive && baseline<2) {
                    directMs+=ms(begin,Clock::now());
                    ++baseline;
                }
#endif
                pending.assign(1,out.back());
                continue;
            }
            unsigned savedPos=pos,savedPrev=prev,savedOlder=older;
            if(!defer) memcpy(rollback.ptr(),state.ptr(),state.b.length);
            proposed+=guesses.size();
            pending.insert(pending.end(),guesses.begin(),guesses.end());
#ifdef Q4_FLASH
            auto t0=Clock::now();
#endif
            trial=defer;
            eval(pending,true);
            trial=false;
#ifdef Q4_FLASH
            auto t1=Clock::now();
            verificationMs+=ms(t0,t1);
#endif
            bool failed=false;
            for(size_t i=0;i<pending.size();++i) {
                int id=emit(logits.at(i*V).ptr());
                if(i<guesses.size()) {
                    if(id!=guesses[i]) {
                        ++rejected;
                        if(!done()) {
                            pos=savedPos; prev=savedPrev; older=savedOlder;
                            if(defer) {
                                commitPrefix(savedPos,i+1);
                                for(size_t j=0;j<=i;++j) {
                                    older=pending[j]==248044?248044:prev;
                                    prev=pending[j];
                                }
                                pos+=i+1;
                                pending.assign(1,id);
                            } else {
                                memcpy(state.ptr(),rollback.ptr(),state.b.length);
                                pending.resize(i+1);
                                pending.push_back(id);
                            }
                            failed=true;
                        }
                        break;
                    }
                    ++accepted;
                }
                if(done()) break;
            }
            if(!failed) {
                if(defer && !done()) commitPrefix(savedPos,pending.size());
                pending.assign(1,out.back());
            }
#ifdef Q4_FLASH
            commitMs+=ms(t1,Clock::now());
            if(adaptive && !done()) {
                // Compare all-in cycle time against the locally measured cost
                // of emitting the same number of verified tokens directly.
                unsigned emitted=unsigned(out.size()-prior);
                if(ms(begin,Clock::now()) > emitted*directMs/baseline) {
                    wins=0;
                    active=emitted>1 && active>2?active/2:0;
                    captureFeatures=active!=0;
                } else if(active==2 && emitted==2 && ++wins>=2) {
                    active=4;
                    wins=0;
                }
            }
#endif
        }
#ifdef Q4_FLASH
        if(adaptive) fprintf(stderr,"adaptive baseline_tokens=%u direct_ms=%.4f final_width=%u\n",
                            baseline,directMs,active);
        fprintf(stderr,"df width=%u cycles=%u predict_ms=%.4f verify_ms=%.4f select_commit_ms=%.4f variant=%u\n",
                width,cycles,predictionMs,verificationMs,commitMs,variant);
#endif
        fprintf(stderr,"draft proposed=%u accepted=%u rejections=%u decode_calls=%u ids=%zu\n",
                proposed,accepted,rejected,calls,out.size());
        return true;
    }

    bool generate(const IDs& prompt,int limit,IDs& out,Clock::time_point& first,ofstream* file) {
#ifdef Q4_FLASH
        need((width>0)==speculative && (!width || (wide && defer)),"inactive draft");
#endif
        if(speculative || neural) return speculate(prompt,limit,out,first,file);
        if(!group) return false;
        auto base=logits;
        *h()={};
        h()->prefix=unsigned(prompt.size());
        eval(prompt);
        first=Clock::now();
        auto collect=[&](unsigned start) {
            need(h()->stop!=2 && h()->count>start && h()->count<=unsigned(limit),"GPU control");
            if(file) {
                auto scores=start && replay.enabled?replay.capture:base;
                file->write((const char*)scores.ptr(),(h()->count-start)*V*4);
                need(bool(*file),"capture");
            }
        };
        collect(0);
        unsigned commits=0;
        double encoding=0,gpuMs=0;
        while(!h()->stop && h()->count<unsigned(limit)) @autoreleasepool {
            unsigned start=h()->count, n=min(group,limit-start);
            need(pos+n<=C,"decode cap");
            auto t0=Clock::now();
            auto cmd=[queue commandBuffer]; enc=[cmd computeCommandEncoder];
            need(enc!=nil,"encoder");
            if(replay.enabled) replay.declare(enc);
            for(unsigned k=0;k<n;++k) {
                if(replay.enabled) {
                    [enc executeCommandsInBuffer:replay.program withRange:NSMakeRange(0,replay.count)];
                    if(file) dispatch("copy_scores",V,{base,replay.capture.at(k*V)});
                } else {
                    logits=base.at(file?k*V:0);
                    feedback();
                    layers();
                    head(0);
                    selectToken();
                }
                ++pos;
            }
            logits=base;
            encoding+=ms(t0,Clock::now());
            finish(cmd); ++commits;
            if(profile) gpuMs+=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
            collect(start);
        }
        if(profile) fprintf(stderr,"E63 replay=%d encode_ms=%.4f gpu_ms=%.4f\n",
                            int(replay.enabled),encoding,gpuMs);
        out.assign(h()->ids,h()->ids+h()->count);
        if(profile) fprintf(stderr,"decode groups %u for %zu ids\n",commits,out.size());
        return true;
    }

    void layers() {
        for(unsigned i=0;i<40;++i) {
            string b="blk."+to_string(i)+".";
            SECTION("ple");
            if(i==1) ngram(b);
            SECTION("mix");
            mix(b+"hc_attn_");
#ifdef Q4_FLASH
            if(captureFeatures) df->capture(*this,i);
#endif
            SECTION(i%4==3?"attention":"linear");
            if(i%4==3) attention(b,i/4); else linear(b,i-i/4);
            dispatch("inject4",8192,{residual,lo,block});
            SECTION("mix");
            mix(b+"hc_ffn_");
            SECTION("ffn");
#ifdef Q4_WINDOWS
            auto normal=ids;
            if(trial) { ids=routes.at(i*64); peers=partners.at(i*64); }
#endif
            ffn(b);
#ifdef Q4_WINDOWS
            ids=normal;
#endif
            dispatch("inject4",8192,{residual,lo,block});
        }
    }
    void head(unsigned slot) {
        auto base=residual;
        residual=base.at(slot*8192);
        batch=1;
        SECTION("head");
        mix("output_hc_",true);
        mv("output",x,logits);
        residual=base;
    }
    void finish(id<MTLCommandBuffer> cmd) {
        [enc endEncoding]; enc=nil;
        [cmd commit]; [cmd waitUntilCompleted];
        if(cmd.error) NSLog(@"%@",cmd.error);
        need(cmd.status==MTLCommandBufferStatusCompleted,"Metal failed");
    }
    const float* eval(const IDs& tokens,bool verifyDraft=false) {
        need(!verifyDraft || ((speculative || neural) && tokens.size()<=8),"draft window");
        need(pos+tokens.size()<=C,"position");
        for(size_t j=0;j<tokens.size();j+=B) @autoreleasepool {
            auto original=residual;
            if(neural) residual=hidden.at(pos*8192);
            auto t0=Clock::now();
            const unsigned n=min<size_t>(B,tokens.size()-j);
            for(unsigned k=0;k<n;++k) inputs(tokens[j+k],k);
            auto t1=Clock::now();
            auto cmd=[queue commandBuffer];
#ifdef Q4_PROBE
            enc=meter->begin(cmd);
#else
            enc=[cmd computeCommandEncoder];
            need(enc!=nil,"encoder");
#endif
            batch=n;
            layers();
            if(j+n==tokens.size()) {
                if(verifyDraft) {
                    auto base=logits;
                    if(wide && n>1) {
                        // The HC head uses a 256-wide projection with a padded
                        // intermediate. Retain the scalar mix for each row.
                        auto orig=residual, dest=x;
                        batch=1;
                        for(unsigned k=0;k<n;++k) {
                            residual=orig.at(k*8192);
                            x=dest.at(k*2048);
                            mix("output_hc_",true);
                        }
                        x=dest; residual=orig;
                        if(trial && (variant&32))
                            dispatch("packed_head",32*V,{weight("output"),x,logits},{n},true);
                        else dispatch("vocab4",32*V,{weight("output"),x,logits},{n},false,(n+3)/4);
                    } else for(unsigned k=0;k<n;++k) {
                        logits=base.at(k*V);
                        head(k);
                    }
                    logits=base;
                } else head(n-1);
                if(group) {
                    h()->prev=prev; h()->older=older;
                    selectToken();
                }
            }
            auto t2=Clock::now();
            finish(cmd);
#ifdef Q4_WINDOWS
            gpuMs=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
#endif
#ifdef Q4_PROBE
            meter->report(pos,n);
#endif
            if(profile) fprintf(stderr,"profile %u %u %.4f %.4f %.4f %.4f\n",pos,n,
                ms(t0,t1),ms(t1,t2),ms(t2,Clock::now()),1000*(cmd.GPUEndTime-cmd.GPUStartTime));
            residual=original;
            pos+=n;
        }
        return logits.ptr();
    }
};

#if !defined(Q4_PROBE) && !defined(Q4_WINDOWS) && !defined(Q4_BLOCK)
int main(int argc,char** argv) {
    try {
        need(argc==2 || argc==3,"target GGUF [capture]");
        Mapping f(argv[1]);
        @autoreleasepool {
            Model model(f);
            if(getenv("AIOS_Q4_TEST")) model.checkSelection();
            return serve(model,argc==3?argv[2]:nullptr);
        }
    } catch(const exception& ex) { cerr<<ex.what()<<"\n"; return 1; }
}
#endif
