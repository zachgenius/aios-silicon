// Included only in the opt-in archived window build.
#include "strict.inc"
static_assert(size(stepNative)==pipelines && size(preNative)==pp::pipelines);
static_assert(blockEnd && blockEnd<size(calls));
#include "strict_pipe.hpp"

static vector<Pipe> archivedGraph(id<MTLDevice> d,const filesystem::path& root,string name,
                                 const bool* flags,unsigned count){
    check([d.name isEqualToString:@"Apple M3 Max"],"M3 Max required");
    string policy=getenv("AIOS_REDUCTION")?getenv("AIOS_REDUCTION"):"native";
    check(policy=="native" || policy=="compiler","reduction mode");
    vector<Pipe> out;
    unsigned selected=0;
    for(unsigned j=0;j<count;j++){
        bool use=policy=="native" && flags[j];
        selected+=use;
        out.push_back(strictPipe(d,root,(use?"native":"")+name+to_string(j),128));
    }
    fprintf(stderr,"strict %s=%u policy=%s selected=%u\n",name.c_str(),count,policy.c_str(),selected);
    return out;
}
