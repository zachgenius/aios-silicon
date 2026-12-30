// Included inside Worker only for a compiler-selected public prefix.
// The artifact contains head-major KV at the original absolute positions.
#include "prefix.inc"
static_assert(prefixCount%tileRows==0 && prefixCount>0 && prefixCount<32768 &&
              size(prefixTokens)==prefixCount && cacheBytes==4);
filesystem::path prefixFile;
bool prefixReady=false;

unsigned resumePrefix(const vector<unsigned>& ids,bool tiled){
    if(!tiled || interval!=1 || ids.size()<=prefixCount ||
       !equal(begin(prefixTokens),end(prefixTokens),ids.begin())){
        prefixReady=false;
        fprintf(stderr,"prefix miss\n");
        return 0;
    }
    if(!prefixReady){
        auto before=batch::Clock::now();
        check(span>prefixCount && getenv("AIOS_REDUCTION") &&
              string(getenv("AIOS_REDUCTION"))=="native","prefix ABI");
        ifstream file(prefixFile,ios::binary);
        check(bool(file),"missing prefix");
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        for(auto b:cache)for(unsigned h=0;h<kv;h++){
            auto dest=static_cast<char*>(b.contents)+size_t(h)*span*dim*cacheBytes;
            constexpr unsigned bytes=prefixCount*dim*cacheBytes;
            check(bool(file.read(dest,bytes)),"prefix length");
            CC_SHA256_Update(&ctx,dest,bytes);
        }
        check(file.peek()==EOF && !file.bad(),"prefix trailing bytes");
        unsigned char hash[32];
        CC_SHA256_Final(hash,&ctx);
        check(!memcmp(prefixDigest,hash,32),"prefix integrity");
        prefixReady=true;
        fprintf(stderr,"prefix restored ms %.4f\n",batch::ms(before,batch::Clock::now()));
    }else fprintf(stderr,"prefix resident\n");
    return prefixCount;
}
