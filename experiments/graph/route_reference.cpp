// Test adapter only. Reuse the established independent FP64 block reference.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
using namespace std;
static void need(bool ok,const char* what) {
    if(!ok){fprintf(stderr,"%s\n",what);exit(1);}
}
#include "../aot/source_block.hpp"

int main(){
    SourceBlock block;
    float x[8192];
    unsigned count=0;
    while(true){
        size_t n=fread(x,1,sizeof(x),stdin);
        if(!n)break;
        need(n==sizeof(x) && ++count<=64,"input");
        Vec output=block.step(Vec(begin(x),end(x)));
        for(const Vec* v:{&output,&block.history,&block.state})
            need(fwrite(v->data(),8,v->size(),stdout)==v->size(),"outputs");
        need(fwrite(block.route.data(),4,8,stdout)==8,"route");
    }
    need(count && feof(stdin) && !ferror(stdin),"missing input");
}
