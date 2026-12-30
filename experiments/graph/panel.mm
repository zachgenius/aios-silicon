// Four independent semantic queries on one matrix program.
// Only the declared answer tokens are projected. No standalone generation.
#define AIOS_PANEL
#include "bound.mm"

struct Request {
    unsigned length[4], option[4], token[4][64];
};
static_assert(sizeof(Request)==264*4);
static_assert(paired && (shortRows==64 || shortRows==256) && batch::vocab==151936);
constexpr unsigned segment=shortRows/4;
static_assert(shortPlan[size(shortPlan)-2].op==Last &&
              shortPlan[size(shortPlan)-1].op==CallGraph);
constexpr auto lastRow=sp::calls[shortPlan[size(shortPlan)-2].at];
constexpr auto headOp=sp::calls[shortPlan[size(shortPlan)-1].at];
static_assert(lastRow.n==1024 && headOp.n==batch::vocab && headOp.threads==32*headOp.n);
static_assert(lastRow.off[4]==headOp.off[0] && headOp.off[1]+2ull*headOp.n*lastRow.n<=weights);

#ifdef AIOS_TRIE
#include "branches.h"
#endif
struct Panel : Bound {
#ifdef AIOS_TRIE
    static_assert(segment==64 && heads==16 && kv==8 && dim==128);
    Branches branches;
#ifdef AIOS_ACTIVATION
    Pipe arrange;
    Buffer staging;
    size_t last=0;
    unsigned inner=0;
    void stageRows(Encoder e,unsigned at) override {
        const auto& op=sp::calls[at];
        unsigned width=depths[at];
        if(width){
            if(last!=op.off[0] || width!=inner){
                [e setComputePipelineState:arrange];
                [e setBytes:&width length:sizeof(width) atIndex:3];
                [e setBuffer:staging offset:0 atIndex:4];
                [e dispatchThreads:MTLSizeMake(branches.active*width/4,1,1)
                   threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                last=op.off[0];
                inner=width;
            }
            [e setBuffer:staging offset:0 atIndex:0];
        }
        if(last && op.off[4]<last+256*inner*4 && last<op.off[4]+op.n*4)last=0;
    }
#endif
    unsigned grid(unsigned at,unsigned threads) override {
        if(!denseRows[at]){
            // Pinned short.inc. Transposes into head-major storage and
            // rotary operators still span the whole physical head stride.
            unsigned k=sp::calls[at].kernel;
#ifdef AIOS_LIVE_HEADS
            if(k==11 || k==13 || k==14 || k==19)
                return threads/(256*4)*branches.active;
#endif
            if(branches.trim && (k==0 || k==8 || k==10 || k==19 || k==21 || k==23)){
                check(threads%256==0,"row grid");
                return threads/256*branches.active;
            }
            return threads;
        }
        check(denseRows[at]==threads,"matrix grid");
        return threads/256*branches.active*tileScale;
    }
    unsigned attentionRows() override { return branches.stride*4; }
    Buffer expand(Encoder e,size_t offset) override {
#ifdef AIOS_ACTIVATION
        last=0;
#endif
        [e setBuffer:branches.layout offset:0 atIndex:7];
        [e setBuffer:data offset:offset atIndex:8];
        [e setBuffer:branches.queries offset:0 atIndex:9];
        return branches.queries;
    }
#endif
    Buffer scores;
    Request request;
    Panel(const filesystem::path& root):Bound(root,shortRows),scores(alloc(16*sizeof(float))) {}

    void project(Encoder e) override {
        [e setComputePipelineState:small[headOp.kernel]];
        for(unsigned r=0;r<4;r++){
#ifdef AIOS_TRIE
            size_t row=branches.leaf[r];
#else
            size_t row=r*segment+request.length[r]-1;
#endif
            [e setBuffer:data offset:lastRow.off[0]+row*lastRow.n*4 atIndex:0];
            for(unsigned c=0;c<4;c++){
                size_t offset=headOp.off[1]+size_t(request.option[c])*lastRow.n*2;
                [e setBuffer:data offset:offset atIndex:1];
                [e setBuffer:scores offset:(r*4+c)*4 atIndex:4];
                [e dispatchThreads:MTLSizeMake(32,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            }
        }
    }

    void evaluate(){
        auto arena=static_cast<unsigned char*>(data.contents);
        auto ids=reinterpret_cast<int64_t*>(arena+sp::inputs[0].off);
        auto pos=reinterpret_cast<int64_t*>(arena+sp::inputs[1].off);
#ifdef AIOS_TRIE
        branches.arrange(request,ids,pos);
#ifdef AIOS_ACTIVATION
        last=0;
#endif
#else
        for(unsigned r=0;r<4;r++){
            check(request.length[r] && request.length[r]<=segment,"length");
            check(request.option[r]<batch::vocab,"option");
            for(unsigned j=0;j<segment;j++){
                auto token=request.token[r][j];
                check(token<batch::vocab,"input");
                ids[r*segment+j]=token;
                pos[r*segment+j]=j;
            }
        }
#endif
        auto err=static_cast<unsigned*>(error.contents);
        *err=0;
        auto cmd=[queue commandBuffer];
        auto e=[cmd computeCommandEncoder];
        check(e,"encoder");
        encode(e,0,shortRows,shortRows,true);
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted && !*err,"panel execution");
        check(fwrite(scores.contents,4,16,stdout)==16 && !fflush(stdout),"output");
    }
};

int main(int argc,char** argv){
    @autoreleasepool {try{
#ifdef AIOS_RESIDUAL_EXIT
        check(argc==2,"depth");
        unsigned depth=stoul(argv[1]);
        check(depth>=1 && depth<=28 && to_string(depth)==argv[1],"depth bounds");
#else
#ifdef AIOS_TRIE
        check(argc==2 && (string(argv[1])=="pack" || string(argv[1])=="share" || string(argv[1])=="rows" || string(argv[1])=="compact"),"mode");
#else
        check(argc==1,"arguments");
#endif
#endif
        Panel panel(filesystem::canonical(argv[0]).parent_path());
#ifdef AIOS_RESIDUAL_EXIT
        panel.stopAt=depth;
#endif
#ifdef AIOS_TRIE
#ifdef AIOS_ACTIVATION
        panel.arrange=strictPipe(panel.device,filesystem::canonical(argv[0]).parent_path(),"activation",128);
        panel.staging=panel.alloc(256*3072*4);
#endif
        panel.branches.layout=panel.alloc(sizeof(RowLayout));
        panel.branches.queries=panel.alloc(256*heads*dim*sizeof(float));
        panel.branches.share=string(argv[1])!="pack";
        panel.branches.compact=string(argv[1])=="compact";
        panel.branches.trim=string(argv[1])=="rows" || panel.branches.compact;
#endif
        unsigned count=0;
        while(true) @autoreleasepool {
            auto n=fread(&panel.request,1,sizeof(Request),stdin);
            if(!n && feof(stdin))break;
            check(n==sizeof(Request) && ++count<=64,"panel bounds");
            panel.evaluate();
        }
        check(count && !ferror(stdin),"no request");
        return 0;
    }catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}
}
