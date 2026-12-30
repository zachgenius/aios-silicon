// E244. Offline compiler and isolated prefix validation. Uses archived GPU code.
#define main WindowMain
#include "../graph/window.mm"
#undef main
#include <random>

struct Probe:Worker{
    using Worker::Worker;
    unsigned char* ptr(size_t off){return static_cast<unsigned char*>(data.contents)+off;}
    double finish(id<MTLCommandBuffer> cmd,Encoder e){
        [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted && !*static_cast<unsigned*>(error.contents),"prefix GPU");
        return 1000*(cmd.GPUEndTime-cmd.GPUStartTime);
    }
#ifdef AIOS_BAKE
    void write(const filesystem::path& root){
        ofstream rope(root/"rope.bin",ios::binary);
        vector<float> tokens(tileRows*4096),positions(tileRows*256);
        for(bool single:{true,false}){
            ofstream file(root/(single?"row.bin":"tile.bin"),ios::binary);
            double gpu=0;
            for(unsigned base=0;base<batch::vocab;base+=tileRows)@autoreleasepool{
                unsigned n=min(tileRows,batch::vocab-base);
                for(unsigned i=0;i<tileRows;i++){
                    reinterpret_cast<int64_t*>(ptr(pp::inputs[0].off))[i]=i<n?base+i:0;
                    reinterpret_cast<int64_t*>(ptr(pp::inputs[1].off))[i]=min(base+i,capacity-1);
                }
                auto cmd=[queue commandBuffer];
                auto e=[cmd computeCommandEncoder];
                Direct d{*this,e,{heads,kv,dim,span,0,tileRows,tileRows,0,0,0},tileRows};
                d.bind(5,error);
                d.bake(single);
                gpu+=finish(cmd,e);
                // Only the offline writer transposes. A table record contains
                // contiguous Q, K and V heads followed by the next token.
                for(unsigned i=0;i<n;i++){
                    for(unsigned h=0;h<32;h++){
                        unsigned part=h<16?0:h<24?1:2;
                        auto src=ptr(Direct::taps[part])+((h-(part==0?0:part==1?16:24))*tileRows+i)*128*4;
                        memcpy(tokens.data()+i*4096+h*128,src,128*4);
                    }
                    if(single && base+i<capacity)
                        for(unsigned j=0;j<2;j++)memcpy(positions.data()+i*256+j*128,
                            ptr(Direct::taps[j+3])+i*128*4,128*4);
                }
                for(unsigned i=0;i<n*4096;i++)check(isfinite(tokens[i]),"invalid token value");
                file.write(reinterpret_cast<char*>(tokens.data()),n*4096*4);
                if(single && base<capacity){
                    unsigned count=min(tileRows,capacity-base)*256;
                    for(unsigned i=0;i<count;i++)check(isfinite(positions[i]),"invalid position value");
                    rope.write(reinterpret_cast<char*>(positions.data()),count*4);
                }
                check(file && rope,"table write");
            }
            file.close();check(bool(file),"close table");
            printf("materialized %s tokens=%u gpu_ms=%.4f\n",single?"row":"tile",batch::vocab,gpu);
        }
        rope.close();check(bool(rope),"close positions");
    }
#else
    void validate(const filesystem::path& root,bool tile){
        unsigned rows=tile?tileRows:1;
        auto io=tile?pp::inputs:inputs;
        Buffer src=allocate(rows*8);
        auto copy=strictPipe(device,root,"stash",128);
        auto saved=lut;
        auto run=[&](unsigned start,unsigned mode,unsigned loops){
            lut=saved;
            if(mode<2)lut.tile=lut.row=nil;
            if(mode==0)lut.rope=nil;
            auto cmd=[queue commandBuffer];
            auto e=[cmd computeCommandEncoder];
            Direct d{*this,e,{heads,kv,dim,span,start,rows,start+rows,0,0,0},rows};
            d.bind(5,error);
            for(unsigned r=0;r<loops;r++){
                // Re-seed the aliased input identically on all paths.
                d.bind(0,src);d.bind(1,data,io[0].off);
                d.dispatch(copy,rows);
                if(tile)d.initialTile();else d.initialRow();
            }
            return finish(cmd,e)*1000/loops;
        };
        mt19937 gen(244);
        for(unsigned r=0;r<16;r++)@autoreleasepool{
            unsigned start=r==0?0:r==1?capacity-rows:gen()%(capacity-rows+1);
            for(unsigned i=0;i<rows;i++){
                static_cast<int64_t*>(src.contents)[i]=r==0?i:r==1?batch::vocab-i-1:gen()%batch::vocab;
                reinterpret_cast<int64_t*>(ptr(io[1].off))[i]=start+i;
            }
            vector<unsigned char> gold;
            for(unsigned mode:{0u,1u,2u}){
                run(start,mode,1);
                vector<unsigned char> result;
                unsigned j=0;
                for(size_t off:(tile?Direct::tilePorts:Direct::rowPorts)){
                    size_t bytes=rows*(j==0?2048:j<3?1024:128)*4;
                    result.insert(result.end(),ptr(off),ptr(off)+bytes);
                    j++;
                }
                if(!mode)gold=result;
                else check(result==gold,"table output differs from archived evaluation");
            }
            unsigned loops=tile?8:128;
            for(unsigned i=0;i<3;i++){
                unsigned mode=(r+i)%3;
                double us=run(start,mode,loops);
                if(r)printf("isolated %s %u %u %.6f\n",tile?"tile":"row",r,mode,us);
            }
        }
        lut=saved;
        printf("PASS %u prefix samples, five identical ports\n",rows*16);
    }
#endif
};

int main(int argc,char** argv){
    try{@autoreleasepool{
        check(argc==2,"image");
        filesystem::path root(argv[1]);
        Probe w(4096,root/"data.bin",true);
        *static_cast<unsigned*>(w.error.contents)=0;
#ifdef AIOS_BAKE
        w.write(root);
#else
        w.validate(root,false);
        w.validate(root,true);
#endif
    }}catch(const exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;}
}
