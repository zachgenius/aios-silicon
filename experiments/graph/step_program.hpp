// The feedback program shares immutable weights, prompt scratch and the two
// private state banks. The chooser and advance commands come from hybrid.mm.
namespace feedback {
#include "step.inc"
static_assert(allocation<=dataBytes && size(code)+2<=8192);

struct Program {
    vector<Pipe> shaders;
    Program(id<MTLDevice> device,const filesystem::path& root){
        for(unsigned i=0;i<kernelCount;i++)
            shaders.push_back(strictPipe(device,root,"step"+to_string(i),128,true));
    }
    void encode(const vector<Pipe>& scalar,Buffer data,Buffer state,Buffer status,
                unsigned bank,auto emit) const {
        for(auto& h:code){
            bool reuse=h.shader<0;
            unsigned j=reuse?unsigned(-1-h.shader):0;
            check(j<size(calls),"feedback shader");
            auto pipe=reuse?scalar.at(calls[j].kernel):shaders.at(h.shader);
            auto c=emit(pipe);
            for(unsigned k=0;k<8;k++){
                size_t offset=h.offset[k];
                if(offset==SIZE_MAX)continue;
                if(h.mask&(1u<<k)){
                    check(offset<2*stride,"feedback state");
                    [c setKernelBuffer:state offset:(offset+bank*stride)%(2*stride) atIndex:k];
                }else{
                    check(offset<data.length,"feedback data");
                    [c setKernelBuffer:data offset:offset atIndex:k];
                }
            }
            [c setKernelBuffer:status offset:0 atIndex:(reuse?5:8)];
            auto count=reuse?calls[j].threads:h.threads;
            check(count,"feedback threads");
            [c concurrentDispatchThreads:MTLSizeMake(count,1,1)
                threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        }
    }
};
}
