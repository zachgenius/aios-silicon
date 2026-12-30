// Optional second representation used for decode projections only.
#include "lossless.inc"
Pipe compressed[pipelines]={};
Buffer decodeWeights;
void loadDecode(const filesystem::path& root){
    string mode=getenv("AIOS_WEIGHT")?getenv("AIOS_WEIGHT"):"raw";
    check(mode=="raw" || mode=="head" || mode=="all","weight mode");
    if(mode=="raw")return;
    decodeWeights=allocate(packedBytes);
    ifstream f(root/"lossless.bin",ios::binary);
    check(f.read(static_cast<char*>(decodeWeights.contents),packedBytes) && f.peek()==EOF,"lossless length");
    unsigned char sha[32];
    static_assert(packedBytes<=UINT32_MAX && sizeof(expected)==32);
    CC_SHA256(decodeWeights.contents,CC_LONG(packedBytes),sha);
    check(!memcmp(expected,sha,32),"lossless digest");
    for(unsigned i=0;i<pipelines;i++)if(stepNative[i] && (mode=="all" || i==calls[size(calls)-1].kernel))
        compressed[i]=strictPipe(device,root,"lossless"+to_string(i),128);
    fprintf(stderr,"decode weights=%s bytes=%zu\n",mode.c_str(),packedBytes);
}
