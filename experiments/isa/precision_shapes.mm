// E175. One serial command at a time. Reuse the actual strict projection archives.
#include "shape_common.hpp"
static void stream(const filesystem::path& dir){
    auto p=strictPipe(device,dir,"stream",128);
    constexpr size_t n=128u<<20;
    auto a=alloc(n),b=alloc(n);
    auto x=static_cast<uint32_t*>(a.contents);
    for(unsigned i=0;i<n/4;i++)x[i]=1664525u*i+1013904223u;
    for(int j=-2;j<9;j++){
        auto ms=timed(3,[&](Encoder e){
            [e setBuffer:a offset:0 atIndex:0];[e setBuffer:b offset:0 atIndex:4];
            launch(e,p,n/16);
        });
        if(j>=0)printf("stream %d %.9f %.5f\n",j,ms,2*n/1e6/ms);
    }
    check(!memcmp(a.contents,b.contents,n),"stream output");
}
struct Variant {string name;Pipe pack,product,resident;};
static float rounded(float x,const string& name){
    if(name=="bf16"){
        auto b=bit_cast<uint32_t>(x);
        return widen((b+0x7fff+((b>>16)&1))>>16);
    }
    if(name=="fp16")return float((_Float16)x);
    return x;
}
static void shape(const filesystem::path& root,const vector<Variant>& modes,Pipe packW,
                  unsigned m,unsigned k,unsigned calls,size_t offset){
    constexpr unsigned rows=256;
    unsigned z[]={0,0,0,0,0,rows,0,0,m,k};
    auto input=alloc(rows*k*4),weight=alloc(m*k*2),w=alloc(weight.length);
    auto out=alloc(rows*m*4+512);
    auto x=static_cast<float*>(input.contents);
    auto b=static_cast<uint16_t*>(weight.contents);
    ifstream file(root/"data.bin",ios::binary);
    check(bool(file.seekg(offset).read((char*)b,weight.length)),"weights");
    uint32_t seed=174;
    for(unsigned i=0;i<rows*k;i++){
        seed=seed*1664525u+1013904223u;
        x[i]=(int(seed>>8)-8388608)*0x1p-22f;
    }
    printf("shape %u %u %u %zu\n",m,k,calls,offset);
    timed(1,[&](Encoder e){
        [e setBuffer:weight offset:0 atIndex:0];[e setBuffer:w offset:0 atIndex:4];
        [e setBytes:z length:sizeof(z) atIndex:3];
        launch(e,packW,m*k/4);
    });
    vector<Buffer> cache;
    for(auto& v:modes)cache.push_back(alloc(rows*k*((v.name=="fp16" || v.name=="bf16")?2:4)));
    auto run=[&](unsigned index,unsigned reps,int phase){
        auto& v=modes[index];
        return timed(reps,[&](Encoder e){
            [e setBytes:z length:sizeof(z) atIndex:3];
            if(phase==0){
                [e setBuffer:input offset:0 atIndex:0];[e setBuffer:cache[index] offset:0 atIndex:4];
                launch(e,v.pack,rows*k/4);
            }
            [e setBuffer:cache[index] offset:0 atIndex:0];[e setBuffer:w offset:0 atIndex:1];
            [e setBuffer:out offset:256 atIndex:4];
            launch(e,phase==2?v.resident:v.product,(rows/32)*(m/32)*32);
        });
    };
    vector<float> ref(rows*m);
    auto raw=static_cast<unsigned char*>(out.contents);
    auto y=reinterpret_cast<float*>(raw+256);
    for(unsigned idx=0;idx<modes.size();idx++)for(int phase:{0,2}){
        auto& v=modes[idx];
        memset(raw,0xa5,out.length);
        run(idx,1,phase);
        for(unsigned j=0;j<256;j++)check(raw[j]==0xa5 && raw[out.length-256+j]==0xa5,"output guard");
        double norm=0,err=0,original=0,delta=0;
        for(unsigned j=0;j<rows*m;j++){
            check(isfinite(y[j]),"nonfinite");
            if(!phase){
                if(!idx)ref[j]=y[j];
                double diff=double(y[j])-ref[j];
                delta+=diff*diff;original+=double(ref[j])*ref[j];
            }
        }
        if(!phase && v.name=="copy")check(!memcmp(y,ref.data(),ref.size()*4),"control drift");
        for(unsigned t=0;t<512;t++){
            unsigned r=(t*97+1)%rows,c=(t*479+7)%m;
            double sum=0;
            for(unsigned j=0;j<k;j++){
                unsigned col=phase==2?j%8:j;
                sum+=double(rounded(x[r*k+col],v.name))*widen(b[c*k+col]);
            }
            double diff=sum-y[r*m+c];
            norm+=sum*sum;err+=diff*diff;
        }
        printf("verify %u %u %s %d scalar %.9g activation_error %.9g\n",
               m,k,v.name.c_str(),phase,sqrt(err/norm),phase?0:sqrt(delta/original));
        check(norm>0 && sqrt(err/norm)<1e-4,"precision reference");
    }
    for(int j=-1;j<8;j++)for(unsigned phase=0;phase<3;phase++)for(unsigned t:{0,1,3,2}){
        unsigned idx=(j+4+t+phase)%4;
        auto ms=run(idx,24,phase);
        if(j>=0)printf("sample %u %u %d %u %s %.9f\n",m,k,j,phase,modes[idx].name.c_str(),ms);
    }
}
int main(int argc,char** argv){
    @autoreleasepool{try{
        bool reverseOrder=argc==3 && string(argv[2])=="--reverse";
        check(argc==2 || reverseOrder,"root");
        filesystem::path dir=argv[1];
        device=MTLCreateSystemDefaultDevice();
        check([device.name isEqualToString:@"Apple M3 Max"],"device");
        gpuQueue=[device newCommandQueue];
        printf("GPU %s\n",device.name.UTF8String);
        vector<Variant> modes;
        for(string name:{"fp32","copy","bf16","fp16"}){
            auto p=strictPipe(device,dir,name+"Product",128);
            printf("pipeline %s lanes=%lu maxThreads=%lu staticShared=%lu\n",name.c_str(),
                   p.threadExecutionWidth,p.maxTotalThreadsPerThreadgroup,p.staticThreadgroupMemoryLength);
            modes.push_back({name,strictPipe(device,dir,name+"Pack",128),p,
                             strictPipe(device,dir,(name=="copy"?"fp32":name)+"Resident",128)});
        }
        auto pack=strictPipe(device,dir,"weightFragments",128);
        stream(dir);
        ifstream list(dir/"shapes.txt");
        struct Shape {unsigned m,k,calls;size_t offset;};
        vector<Shape> shapes;
        Shape item;
        while(list>>item.m>>item.k>>item.calls>>item.offset)shapes.push_back(item);
        check(shapes.size()==5 && list.eof(),"schedule");
        if(reverseOrder)reverse(shapes.begin(),shapes.end());
        for(auto [m,k,calls,offset]:shapes){
            check(m && k && m<=4096 && k<=4096 && !(m%32 || k%32),"shape");
            @autoreleasepool{shape(dir,modes,pack,m,k,calls,offset);}
        }
        puts("PASS measured stream, 5 original-weight shapes, precision references, guards and control");
        return 0;
    }catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}
}
