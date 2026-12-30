// Included only by the opt-in archived table worker, inside Worker.
struct Tables {
    Buffer row=nil,tile=nil,rope=nil,ids=nil;
    Pipe gather=nil,trig=nil,stash=nil;
#ifndef AIOS_BAKE
#include "lookup.inc"
    void loadTables(Worker& w,const filesystem::path& root) {
        string mode=getenv("AIOS_LOOKUP")?getenv("AIOS_LOOKUP"):"both";
#ifdef AIOS_COMPACT
        check(mode=="fused" || mode=="compact","compact table mode");
#else
        if(mode=="off")return;
        check(mode=="rope" || mode=="row" || mode=="tile" || mode=="both","table mode");
#endif
        check(getenv("AIOS_REDUCTION") && string(getenv("AIOS_REDUCTION"))=="native","table arithmetic");
        auto read=[&](const char* name,unsigned index,size_t bytes){
            ifstream f(root/name,ios::binary);
            check(bool(f),"missing table");
            Buffer b=w.allocate(bytes);
            check(bool(f.read(static_cast<char*>(b.contents),bytes)) && f.peek()==EOF,"table length");
            unsigned char hash[32];
            check(bytes<=UINT32_MAX,"table size");
            CC_SHA256(b.contents,CC_LONG(bytes),hash);
            char hex[65];
            for(unsigned j=0;j<32;j++)snprintf(hex+2*j,3,"%02x",hash[j]);
            check(!strcmp(hex,expected[index]),"table digest mismatch");
            return b;
        };
        auto start=batch::Clock::now();
        constexpr size_t size=size_t(batch::vocab)*4096*4;
        static_assert(batch::vocab==151936 && heads==16 && kv==8 && dim==128);
        rope=read("rope.bin",2,size_t(capacity)*256*4);
#ifdef AIOS_COMPACT
        trig=strictPipe(w.device,root,"rotateStore",128);
        if(mode=="compact"){
            row=read("row.bin",0,1024*16384);
            ids=w.allocate(6*12);
            gather=strictPipe(w.device,root,"compact",128);
        }
#else
        trig=strictPipe(w.device,root,"trig",128);
        if(mode=="row" || mode=="both")row=read("row.bin",0,size);
        if((mode=="tile" || mode=="both") && w.span>=tileRows){
            tile=read("tile.bin",1,size);
            ids=w.allocate(tileRows*8);
            stash=strictPipe(w.device,root,"stash",128);
        }
        if(row || tile)gather=strictPipe(w.device,root,"gather",128);
#endif
        fprintf(stderr,"tables %s row=%d tile=%d load_ms=%.3f\n",mode.c_str(),int(row!=nil),int(tile!=nil),
                batch::ms(start,batch::Clock::now()));
    }
#endif
} lut;
