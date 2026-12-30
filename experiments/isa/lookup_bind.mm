// E245 follow-up. Same 31 GPU gathers and addresses within each buffer.
// All buffers stay allocated. Only the length of the bound resource varies.
#define main WindowMain
#include "../graph/window.mm"
#undef main
#include <random>

int main(int argc,char** argv){
    try{@autoreleasepool{
        check(argc==3 && (string(argv[2])=="bind" || string(argv[2])=="spaced"),"image and cadence");
        double pause=string(argv[2])=="spaced"?.35:.04;
        printf("pause seconds %.2f\n",pause);
        Worker w(4096+31,filesystem::path(argv[1])/"data.bin",true);
        auto& lut=w.lut;
        check(lut.row && lut.rope && !lut.tile,"row mode");
        Buffer full=lut.row;
        vector<Buffer> buffers;
        for(unsigned mb:{1,64,512,2047}){
            auto b=w.allocate(size_t(mb)<<20);
            memcpy(b.contents,full.contents,b.length);
            buffers.push_back(b);
        }
        buffers.push_back(full);
        auto m=static_cast<unsigned char*>(w.data.contents);
        *static_cast<unsigned*>(w.error.contents)=0;
        mt19937 gen(245);
        vector<unsigned> order={0,1,2,3,4};
        for(int r=-2;r<12;r++){
            if(!(r%2))shuffle(order.begin(),order.end(),gen);
            else reverse(order.begin(),order.end());
            unsigned id=gen()%64;
            for(unsigned i:order)@autoreleasepool{
                [NSThread sleepForTimeInterval:pause];
                lut.row=buffers[i];
                *reinterpret_cast<int64_t*>(m+inputs[0].off)=id;
                auto start=batch::Clock::now();
                auto cmd=[w.queue commandBuffer];
                auto e=[cmd computeCommandEncoder];
                for(unsigned j=0;j<31;j++){
                    Worker::Direct d{w,e,{heads,kv,dim,w.span,4096+j,1,4097+j,0,0,0},1};
                    d.bind(5,w.error);
                    d.initialRow();
                }
                [e endEncoding];
                auto encoded=batch::Clock::now();
                [cmd commit]; [cmd waitUntilCompleted];
                double wall=batch::ms(start,batch::Clock::now());
                double host=batch::ms(start,encoded);
                double gpu=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
                check(cmd.status==MTLCommandBufferStatusCompleted && gpu>0 && wall>=gpu &&
                      !*static_cast<unsigned*>(w.error.contents),"execution");
                auto gold=static_cast<unsigned char*>(full.contents)+id*16384;
                for(unsigned p=0;p<3;p++){
                    check(!memcmp(m+Worker::Direct::rowPorts[p],gold,p?4096:8192),"lookup mismatch");
                    gold+=p?4096:8192;
                }
                printf("bind %d %u %zu %.6f %.6f %.6f %.6f\n",r,id,size_t(lut.row.length),
                       wall,gpu,host,wall-gpu-host);
                fflush(stdout);
            }
        }
        puts("PASS 31 identical row operations per command, all QKV results match");
    }}catch(const exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;}
}
