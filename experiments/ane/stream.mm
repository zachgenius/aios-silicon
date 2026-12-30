#include "../isa/shape_common.hpp"
#include "plan.inc"
int main(int argc,char** argv){
    @autoreleasepool{try{
        device=MTLCreateSystemDefaultDevice();
        check([device.name isEqualToString:@"Apple M3 Max"],"target");
        gpuQueue=[device newCommandQueue];
        check(argc==2 && gpuQueue,"setup");
        filesystem::path base=argv[1],dir=filesystem::canonical(argv[0]).parent_path();
        auto weights=alloc(bytes),x=alloc(pitch*2),y=alloc(footprint),gold=alloc(footprint);
        auto digest=alloc(bytes/1024);
        ifstream f(base/"data.bin",ios::binary);
        check(bool(f.read((char*)weights.contents,bytes)),"weights");
        for(unsigned i=0;i<pitch/2;i++)((float*)x.contents)[i]=(int(i*317%997)-498)*0.001f;
        auto read=strictPipe(device,dir,"stream",128);
        Pipe single[32]={},multi[32]={};
        for(auto c:plan)if(!single[c.k]){
            single[c.k]=strictPipe(device,base,"nativestep"+to_string(c.k),128);
            multi[c.k]=strictPipe(device,dir,"two"+to_string(c.k),128);
        }
        auto run=[&](int mode){
            return timed(2,[&](Encoder e){
                if(mode==0){
                    [e setBuffer:weights offset:0 atIndex:0];
                    [e setBuffer:digest offset:0 atIndex:1];
                    launch(e,read,bytes/128);
                    return;
                }
                for(auto c:plan){
                    [e setBuffer:weights offset:c.offset atIndex:1];
                    for(int row=0;row<(mode==2?2:1);row++){
                        [e setBuffer:x offset:row*pitch atIndex:0];
                        [e setBuffer:mode==2?gold:y offset:c.out+row*pitch atIndex:4];
                        launch(e,mode==3?multi[c.k]:single[c.k],c.m*32);
                    }
                }
            });
        };
        run(0);
        auto raw=(uint32_t*)weights.contents;
        auto sums=(uint32_t*)digest.contents;
        for(size_t i=0;i<bytes/4096;i++){
            uint32_t expected=0;
            for(size_t j=0;j<1024;j++)expected+=raw[1024*i+j];
            check(sums[i]==expected,"read checksum");
        }
        run(1);run(2);run(3);
        for(auto c:plan)for(unsigned row=0;row<2;row++){
            size_t off=c.out+pitch*row;
            check(!memcmp((char*)gold.contents+off,(char*)y.contents+off,c.m*4),"projection result");
        }
        printf("PASS Apple M3 Max %zu stream checksums, %zu projection pairs\n",bytes/4096,size(plan));
        for(int trial=0;trial<12;trial++)for(int j:{0,1,3,2}){
            int mode=(trial+j)%4;
            printf("trial %d %d %.7f\n",trial,mode,run(mode));
        }
    }catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}
}
