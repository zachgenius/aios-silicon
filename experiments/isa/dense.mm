// One linked Y = X W^T operator. All tensor dimensions and the digest are
// embedded by the offline compiler. The only request inputs are rows and X.
#include "shape_common.hpp"
#include <CommonCrypto/CommonDigest.h>
#include "dense.inc"

int main(int argc,char** argv) {
    @autoreleasepool {try {
        static_assert(M%32==0 && K%32==0 && M>=cols && K>=inner);
        static_assert(size_t(M)*K*item<=512ull<<20 && max(M,K)<=65536);
        check(argc==1,"expected binary input on stdin");
        auto root=filesystem::canonical(argv[0]).parent_path();
        uint32_t n=0;
        check(fread(&n,4,1,stdin)==1 && n>0 && n<=256,"row limit");
        const unsigned rows=(n+31)&~31u;
        device=MTLCreateSystemDefaultDevice();
        gpuQueue=[device newCommandQueue];
        check(gpuQueue,"device");
        size_t nw=size_t(M)*K*item,nx=rows*K*4,ny=rows*M*4;
        check(nw+nx+ny<=device.recommendedMaxWorkingSetSize &&
              max({nw,nx,ny})<=device.maxBufferLength,"memory budget");
        auto x=alloc(nx),w=alloc(nw),y=alloc(ny);
        auto input=static_cast<float*>(x.contents);
        memset(input,0,nx);
        for(unsigned i=0;i<n;i++)
            check(fread(input+i*K,4,inner,stdin)==inner,"input length");
        check(getchar()==EOF && !ferror(stdin),"trailing input");
        ifstream f(root/"weights.bin",ios::binary);
        check(bool(f.read((char*)w.contents,nw)) && f.peek()==EOF,"weight extent");
        unsigned char hash[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(w.contents,CC_LONG(nw),hash);
        check(!memcmp(hash,expected,sizeof(hash)),"weight digest");
        auto p=strictPipe(device,root,"dense",64);
        auto cmd=[gpuQueue commandBuffer];
        auto e=[cmd computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setBuffer:x offset:0 atIndex:0];
        [e setBuffer:w offset:0 atIndex:1];
        [e setBuffer:y offset:0 atIndex:4];
        unsigned z[]={0,0,0,0,0,rows,0,0,M,K};
        [e setBytes:z length:sizeof(z) atIndex:3];
        [e dispatchThreads:MTLSizeMake(rows/32*(M/32)*32,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted,"matrix execution");
        auto out=static_cast<float*>(y.contents);
        for(unsigned i=0;i<rows*M;i++)check(isfinite(out[i]),"nonfinite");
        for(unsigned i=0;i<n;i++)check(fwrite(out+i*M,4,cols,stdout)==cols,"output");
        fprintf(stderr,"GPU %s direct %ux%ux%u buffers=%zu\n",device.name.UTF8String,n,cols,inner,nw+nx+ny);
        return 0;
    }catch(const exception& e){
        fprintf(stderr,"%s\n",e.what());
        return 1;
    }}
}
