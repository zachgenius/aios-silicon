// E346–347. Only included in the separate audit executable.
namespace cost {
struct Field { unsigned value,sum,bytes,x; };
#include "feedback.inc"
static_assert(size(fields)==size(calls));
enum Mode : unsigned { Stock, Prefix, Record, Cached, NoHead, NoBody, Scan, Sham, Empty, RecordX, Linear, CheckX, MinimalX, Count };
static unsigned count(unsigned mode,unsigned i){
    bool matrix=fields[i].bytes;
    bool write=locations[i][4]>=0;
    if(mode==RecordX)return 1+2*matrix+write;
    if(mode>=Linear)return matrix ? 2+(mode==CheckX) : write+(mode==MinimalX);
    if(mode==Empty)return 1+!matrix;
    return 1+(matrix && (mode==Record || mode==Scan || mode==Sham));
}
struct Probe {
    Buffer values,sums,boundary;
    unsigned stateSize[size(calls)]={};
    unsigned captured=0;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    Pipe record,restore,scan,recordX,restoreX;
    vector<unsigned> expected,prompt;
    unsigned available=0;
    Probe(id<MTLDevice> device,const filesystem::path& root,Buffer data,auto shared){
        boundary=shared(rows*boundaryBytes);
        recordX=strictPipe(device,root,"recordX",128,true);
        restoreX=strictPipe(device,root,"restoreX",128,true);
        values=shared(rows*valueBytes);
        sums=shared(rows*sumBytes);
        record=strictPipe(device,root,"recordY",128,true);
        restore=strictPipe(device,root,"restoreY",128,true);
        scan=strictPipe(device,root,"scanW",128,true);
        check(scan.threadExecutionWidth==32,"scan SIMD width");
        expected.resize(sumBytes/4);
        size_t v=0,s=0,x=0;
        for(unsigned i=0;i<size(calls);i++){
            auto f=fields[i];
            auto loc=locations[i][4];
            if(loc>=0){
                for(unsigned j=0;j<size(saved);j++)if(saved[j]==loc)stateSize[i]=outputs[j].n;
                check(!f.bytes && stateSize[i] && !(stateSize[i]%8) && loc>=stride &&
                      loc+stateSize[i]<=2*stride,"state write");
            }
            if(!f.bytes)continue;
            auto& h=calls[i];
            check(f.value==v && f.sum==s && !((f.bytes%4096)|(h.n%4)) &&
                  locations[i][1]<0 && locations[i][4]<0 && h.off[1]+f.bytes<=weights &&
                  h.off[4]>=weights && h.off[4]+4*h.n<=arena,"projection binding");
            size_t input=2ull*f.bytes/h.n;
            check(f.x==x && !(input%8) && locations[i][0]<0 && h.off[0]>=weights &&
                  h.off[0]+input<=arena,"projection input");
            x+=input;
            v+=4*h.n;
            s+=f.bytes/1024;
            check(v<=valueBytes && s<=sumBytes,"projection range");
            auto w=reinterpret_cast<const unsigned*>(static_cast<const char*>(data.contents)+h.off[1]);
            for(unsigned chunk=0;chunk<f.bytes/4096;chunk++){
                unsigned x=0;
                for(unsigned j=0;j<1024;j++)x^=w[chunk*1024+j];
                expected[f.sum/4+chunk]=x;
            }
        }
        check(v==valueBytes && s==sumBytes && x+stride==boundaryBytes,"coverage");
    }
    void begin(unsigned mode,const unsigned* ids,unsigned n,unsigned limit,unsigned interval,unsigned eos){
        check(mode!=Prefix && limit<=rows+1 && interval==64 && eos==UINT32_MAX,"diagnostic bounds");
        if(mode==Record || mode==RecordX){
            captured=mode;
            prompt.assign(ids,ids+n);
            available=limit-1;
        }else if((mode>=Cached && mode<=Sham) || mode>=Linear){
            check(captured==(mode>=Linear?RecordX:Record),"uncaptured trajectory");
            if(mode==CheckX)check(limit-1==available,"full check required");
            check(available && limit-1<=available && prompt.size()==n &&
                  equal(prompt.begin(),prompt.end(),ids),"uncaptured trajectory");
        }
        if(mode==Scan)memset(sums.contents,0xa5,sums.length);
    }
    void verify(unsigned mode,unsigned limit){
        if(mode==RecordX || mode==CheckX){
            unsigned char current[CC_SHA256_DIGEST_LENGTH];
            CC_SHA256(values.contents,(limit-1)*valueBytes,current);
            if(mode==RecordX)copy_n(current,sizeof(current),digest);
            else check(equal(digest,digest+sizeof(digest),current),"projection output bytes");
            memset(values.contents,0xa5,values.length);
        }
        if(mode!=Scan)return;
        auto out=static_cast<const unsigned*>(sums.contents);
        for(unsigned j=0;j<limit-1;j++)
            check(equal(expected.begin(),expected.end(),out+j*expected.size()),"weight checksum");
    }
    void encode(unsigned mode,unsigned i,unsigned bank,Buffer data,Buffer state,Buffer tape,auto append,auto real,auto minimal){
        auto f=fields[i];
        bool saving=mode==RecordX;
        auto transfer=[&](Buffer b,size_t off,size_t slot,unsigned bytes){
            auto c=append(saving?recordX:restoreX);
            [c setKernelBuffer:b offset:off atIndex:0];
            [c setKernelBuffer:boundary offset:slot atIndex:1];
            [c setKernelBuffer:tape offset:0 atIndex:2];
            [c concurrentDispatchThreads:MTLSizeMake(bytes/8,1,1)
                   threadsPerThreadgroup:MTLSizeMake(min(128u,bytes/8),1,1)];
        };
        if(mode>=RecordX && !f.bytes){
            if(saving)real();
            if(mode==MinimalX)minimal();
            if(stateSize[i]){
                auto off=locations[i][4];
                transfer(state,(off+bank*stride)%(2*stride),off-stride,stateSize[i]);
            }
            return;
        }
        if(!f.bytes){
            real();
            if(mode==Empty)minimal();
            return;
        }
        auto& h=calls[i];
        auto issue=[&](Pipe pipe,bool reading){
            auto c=append(pipe);
            [c setKernelBuffer:data offset:h.off[reading?1:4] atIndex:0];
            [c setKernelBuffer:(reading?sums:values) offset:(reading?f.sum:f.value) atIndex:1];
            [c setKernelBuffer:tape offset:0 atIndex:2];
            unsigned threads=reading?f.bytes/128:h.n/4;
            [c concurrentDispatchThreads:MTLSizeMake(threads,1,1)
                   threadsPerThreadgroup:MTLSizeMake(min(128u,threads),1,1)];
        };
        if(mode>=RecordX){
            transfer(data,h.off[0],stride+f.x,2ull*f.bytes/h.n);
            real();
            if(saving || mode==CheckX)issue(record,false);
            return;
        }
        if(mode==Scan)issue(scan,true);
        if(mode==Sham)minimal();
        if(mode==Cached || mode==Scan || mode==Sham ||
           (mode==NoHead && profileGroup[i]==1) || (mode==NoBody && profileGroup[i]==2))
            issue(restore,false);
        else real();
        if(mode==Record)issue(record,false);
    }
};
}
