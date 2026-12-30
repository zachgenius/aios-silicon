// E365. Included only inside tile in the separate trajectory audit worker.
namespace probe {
struct Field { unsigned value,sum,bytes,x; };
#include "feedback.inc"
static_assert(width==2 && banks==4 && size(fields)==size(calls));
enum Mode : unsigned { Serial, Stock, Capture, Check, Matrices, Cached, Count };

constexpr unsigned inputBytes=boundaryBytes-stride;
constexpr unsigned alignRow(unsigned n){return (n+255)&~255u;}
constexpr unsigned sizeOf(unsigned mode){
    if(mode<Capture)return length;
    unsigned n=5; // Four controls and one copy of two whole state banks.
    for(auto& r:code){
        auto f=fields[r.index];
        if(!f.bytes){n+=mode==Capture;continue;}
        if(mode!=Cached)n+=2; // Copy input pair and run the original kernel.
        if(mode!=Matrices)n+=alignRow(4*calls[r.index].n)==4*calls[r.index].n?1:2;
    }
    return n;
}
static_assert(sizeOf(Capture)<=8192 && sizeOf(Check)<=8192);
struct Recorder {
    Buffer x,y;
    Pipe saveX,loadX,saveY,loadY,commit;
    vector<unsigned> key;
    string route;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    Recorder(id<MTLDevice> device,const filesystem::path& root,auto shared){
        constexpr size_t reserve=2ull*rows*(boundaryBytes+valueBytes);
        check(reserve+allocation+banks*stride+2*stride<=device.recommendedMaxWorkingSetSize,"probe budget");
        x=shared(2ull*rows*boundaryBytes);
        y=shared(2ull*rows*valueBytes);
        saveX=strictPipe(device,root,"recordX",128,true);
        loadX=strictPipe(device,root,"restoreX",128,true);
        saveY=strictPipe(device,root,"recordY",128,true);
        loadY=strictPipe(device,root,"restoreY",128,true);
        commit=strictPipe(device,root,"pairCommit",128,true);
        bool seen[size(calls)]={};
        unsigned count=0;
        size_t xs=0,ys=0;
        for(auto& r:code){
            auto f=fields[r.index];
            if(!f.bytes)continue;
            auto& h=calls[r.index];
            check(!seen[r.index] && !r.privateMask && r.kernel>=0 && r.off[1]==h.off[1] &&
                  r.off[1]+f.bytes<=weights && h.count==2,"paired projection");
            seen[r.index]=true;
            unsigned a=2ull*f.bytes/h.n,b=4*h.n;
            check(alignRow(a)==a && !(b%16) && f.x+a<=inputBytes && f.value+b<=valueBytes &&
                  r.off[0]>=weights && r.off[0]+2*a<=allocation &&
                  r.off[4]>=weights && r.off[4]+alignRow(b)+b<=allocation,"projection bounds");
            xs+=a;ys+=b;count++;
        }
        check(xs==inputBytes && ys==valueBytes,"incomplete matrix coverage");
        fprintf(stderr,"probe bytes=%zu projections=%u pair input=%u output=%u state=%zu\n",
                reserve,count,2*inputBytes,2*valueBytes,2*stride);
    }
    void begin(unsigned mode,const unsigned* ids,unsigned n,unsigned k,unsigned eos,const Offer& p){
        check(k<=rows+1,"probe length");
        if(mode<Capture)return;
        check(k>=3,"empty trajectory");
        vector<unsigned> signature{n,k,eos};
        signature.insert(signature.end(),ids,ids+n);
        signature.insert(signature.end(),p.guess+1,p.guess+k);
        if(mode==Capture)key=signature;
        else check(signature==key,"uncaptured trajectory");
        if(mode==Capture || mode==Check)memset(y.contents,mode==Capture?0:0xa5,y.length);
    }
    void finish(unsigned mode,const string& path){
        if(mode<Capture)return;
        if(mode==Capture)route=path;
        check(route==path,"different route");
        if(mode!=Capture && mode!=Check)return;
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        unsigned pos=0;
        for(char c:path){
            if(c=='s'||c=='-')break;
            check((c=='1'||c=='2') && pos<rows,"pair index");
            CC_SHA256_Update(&ctx,static_cast<const char*>(y.contents)+pos*2*valueBytes,2*valueBytes);
            pos+=c-'0';
        }
        unsigned char result[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_Final(result,&ctx);
        if(mode==Capture)copy_n(result,sizeof result,digest);
        else check(equal(digest,digest+sizeof digest,result),"paired projection outputs");
    }
    void transfer(bool record,bool output,Buffer b,size_t off,size_t slot,unsigned bytes,
                  Buffer tape,auto command,auto dispatch){
        auto c=command(output?(record?saveY:loadY):(record?saveX:loadX));
        [c setKernelBuffer:b offset:off atIndex:0];
        [c setKernelBuffer:(output?y:x) offset:slot atIndex:1];
        [c setKernelBuffer:tape offset:0 atIndex:2];
        dispatch(c,bytes/(output?16:8));
    }
    void encode(unsigned mode,const TileCall& r,Buffer data,Buffer tape,auto command,auto dispatch,auto real){
        auto f=fields[r.index];
        if(!f.bytes){
            if(mode==Capture)real();
            return;
        }
        auto n=calls[r.index].n;
        if(mode!=Cached){
            transfer(mode==Capture,false,data,r.off[0],2*f.x,4ull*f.bytes/n,tape,command,dispatch);
            real();
        }
        if(mode==Matrices)return;
        // Pack logical bytes only. Small outputs have a 256-byte pitch.
        unsigned bytes=4*n;
        unsigned copies=alignRow(bytes)==bytes?1:2;
        for(unsigned j=0;j<copies;j++)
            transfer(mode!=Cached,true,data,r.off[4]+j*alignRow(bytes),2*f.value+j*bytes,
                     2*bytes/copies,tape,command,dispatch);
    }
};
}
