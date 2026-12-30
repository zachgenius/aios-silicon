// E183. Same input, weights and packing for four schedules.
#include "shape_common.hpp"
struct Candidate {string name;Pipe pipe;};
static void test(const filesystem::path& dir,const vector<Candidate>& modes,Pipe merge,Pipe packX,Pipe packW,
                 unsigned m,unsigned k,unsigned calls,size_t offset){
    constexpr unsigned rows=256;
    unsigned z[]={0,0,0,0,0,rows,0,0,m,k};
    auto input=alloc(rows*k*4),weight=alloc(m*k*2),w=alloc(weight.length),act=alloc(input.length);
    size_t bytes=rows*m*4;
    auto out=alloc(bytes+512),temp=alloc(2*bytes+512);
    auto x=static_cast<float*>(input.contents);
    auto b=static_cast<uint16_t*>(weight.contents);
    ifstream file(dir/"data.bin",ios::binary);
    check(bool(file.seekg(offset).read((char*)b,weight.length)),"weights");
    uint32_t seed=183;
    for(unsigned i=0;i<rows*k;i++){
        seed=seed*1664525u+1013904223u;
        x[i]=(int(seed>>8)-8388608)*0x1p-22f;
    }
    timed(1,[&](Encoder e){
        [e setBytes:z length:sizeof(z) atIndex:3];
        [e setBuffer:weight offset:0 atIndex:0];[e setBuffer:w offset:0 atIndex:4];
        launch(e,packW,m*k/4);
        [e setBuffer:input offset:0 atIndex:0];[e setBuffer:act offset:0 atIndex:4];
        launch(e,packX,rows*k/4);
    });
    auto run=[&](unsigned idx,unsigned reps){
        return timed(reps,[&](Encoder e){
            [e setBytes:z length:sizeof(z) atIndex:3];
            [e setBuffer:act offset:0 atIndex:0];[e setBuffer:w offset:0 atIndex:1];
            [e setBuffer:(idx==3?temp:out) offset:256 atIndex:4];
            launch(e,modes[idx].pipe,rows/32*(m/32)*32*(idx==0?1:2));
            if(idx==3){
                [e setBuffer:temp offset:256 atIndex:0];[e setBuffer:out offset:256 atIndex:4];
                launch(e,merge,rows*m/4);
            }
        });
    };
    vector<float> ref(rows*m);
    for(unsigned i=0;i<4;i++){
        memset(out.contents,0xa5,out.length);
        memset(temp.contents,0xa5,temp.length);
        run(i,1);
        for(Buffer buf:{out,temp}){
            auto raw=static_cast<unsigned char*>(buf.contents);
            for(unsigned t=0;t<256;t++)check(raw[t]==0xa5 && raw[buf.length-256+t]==0xa5,"guard");
        }
        auto y=static_cast<float*>(out.contents)+64;
        if(!i)memcpy(ref.data(),y,bytes);
        double diff=0,norm=0,scalar=0,base=0;
        for(unsigned t=0;t<rows*m;t++){
            double d=y[t]-ref[t];
            diff+=d*d;norm+=double(ref[t])*ref[t];
        }
        for(unsigned t=0;t<512;t++){
            unsigned r=(t*97+1)%rows,c=(t*479+7)%m;
            double sum=0;
            for(unsigned j=0;j<k;j++)sum+=double(x[r*k+j])*widen(b[c*k+j]);
            double d=sum-y[r*m+c];
            scalar+=d*d;base+=sum*sum;
        }
        check(norm>0 && base>0 && sqrt(diff/norm)<1e-4 && sqrt(scalar/base)<1e-4,"numeric");
        printf("check %u %u %u %s %.9g %.9g exact=%d\n",m,k,calls,modes[i].name.c_str(),
               sqrt(diff/norm),sqrt(scalar/base),!memcmp(y,ref.data(),bytes));
    }
    for(int j=-1;j<12;j++)for(unsigned t:{0,1,3,2}){
        unsigned i=(j+t+4)%4;
        double ms=run(i,24);
        if(j>=0)printf("trial %u %u %d %s %.9f\n",m,k,j,modes[i].name.c_str(),ms);
    }
}
int main(int argc,char** argv){
    @autoreleasepool{try{
        check(argc==2,"root");
        filesystem::path dir=argv[1];
        device=MTLCreateSystemDefaultDevice();
        check([device.name isEqualToString:@"Apple M3 Max"],"device");
        gpuQueue=[device newCommandQueue];
        auto pipe=[&](string key){return strictPipe(device,dir,key,128);};
        vector<Candidate> modes;
        for(string key:{"squareFragments","wideFragments","tallFragments","splitK"})
            modes.push_back({key,pipe(key)});
        ifstream list(dir/"shapes.txt");
        unsigned m,k,n,count=0;
        size_t off;
        while(list>>m>>k>>n>>off){
            check(m && k && m<=4096 && k<=4096 && !(m%32 || k%32),"shape");
            @autoreleasepool{test(dir,modes,pipe("splitMerge"),pipe("activationFragments"),
                                  pipe("weightFragments"),m,k,n,off);}
            count++;
        }
        check(count==5,"coverage");
        puts("PASS five shapes and four schedules on Apple M3 Max");
        return 0;
    }catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}
}
