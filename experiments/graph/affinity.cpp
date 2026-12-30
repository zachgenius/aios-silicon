// A distinct evidence function, not a shortcut for transformer logits.
// Read only requested rows of the two original BF16 tables.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

using namespace std;
struct Request { uint32_t n[4], option[4], ids[4][64]; };
static_assert(sizeof(Request)==264*4);
static void check(bool ok){if(!ok)throw runtime_error("table worker");}

int main(int argc,char **argv){
    try{
        check(argc==9);
        int fd=open(argv[1],O_RDONLY);
        struct stat st{};
        check(fd>=0 && fstat(fd,&st)==0 && st.st_size>0);
        auto base=static_cast<const char*>(mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0));
        close(fd);
        check(base!=MAP_FAILED);
        size_t dim=stoul(argv[2]), count=stoul(argv[3]);
        check(dim && dim<=8192 && count && count<=1000000);
        const uint16_t *tables[2];
        double weights[2];
        for(unsigned t=0;t<2;t++){
            size_t off=stoul(argv[4+2*t]);
            check(off%2==0 && off<size_t(st.st_size) && dim*count*2<=st.st_size-off);
            tables[t]=reinterpret_cast<const uint16_t*>(base+off);
            weights[t]=stod(argv[5+2*t]);
        }
        bool maximum=stoi(argv[8])!=0;
        auto value=[](uint16_t x){return bit_cast<float>(uint32_t(x)<<16);};
        Request q;
        unsigned jobs=0;
        for(;;){
            auto n=fread(&q,1,sizeof(q),stdin);
            if(!n && feof(stdin))break;
            check(n==sizeof(q) && ++jobs<=64);
            float scores[4][4]={};
            for(unsigned i=0;i<4;i++){
                check(q.n[i] && q.n[i]<=64 && q.option[i]<count);
                for(unsigned j=0;j<q.n[i];j++)check(q.ids[i][j]<count);
            }
            for(unsigned t=0;t<2;t++)if(weights[t]){
                for(unsigned r=0;r<4;r++)for(unsigned c=0;c<4;c++){
                    auto a=tables[t]+q.option[c]*dim;
                    double score=maximum?-2:0;
                    for(unsigned j=0;j<q.n[r];j++){
                        auto b=tables[t]+q.ids[r][j]*dim;
                        double p=0,x=0,y=0;
                        for(size_t k=0;k<dim;k++){
                            double u=value(a[k]), v=value(b[k]);
                            p+=u*v; x+=u*u; y+=v*v;
                        }
                        check(x>0 && y>0);
                        double cosine=p/sqrt(x*y);
                        score=maximum?fmax(score,cosine):score+cosine;
                    }
                    scores[r][c]+=weights[t]*score;
                }
            }
            check(fwrite(scores,4,16,stdout)==16 && !fflush(stdout));
        }
        check(jobs && !ferror(stdin));
        munmap(const_cast<char*>(base),st.st_size);
        return 0;
    }catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
