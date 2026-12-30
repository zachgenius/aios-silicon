// Fixed wire limits, dynamic parent/token interning. Request-local only.
#include <unordered_map>
#include "dense_rows.inc"
struct RowLayout {
    unsigned node[256], owner[256];
};
struct Branches {
    bool share=true, trim=false, compact=false;
    Buffer layout,queries;
    unsigned leaf[4], active, stride;
    void arrange(const Request& req, int64_t* ids, int64_t* pos){
        RowLayout plan{};
        unordered_map<uint64_t,unsigned> index;
        auto longest=*max_element(req.length,req.length+4);
        check(longest<=64,"length");
        stride=compact?(longest+15)/16*16:64;
        unsigned count=0;
        for(unsigned r=0;r<4;r++){
            check(req.length[r] && req.length[r]<=64,"length");
            check(req.option[r]<batch::vocab,"option");
            unsigned parent=256;
            for(unsigned j=0;j<64;j++){
                unsigned token=req.token[r][j];
                check(token<batch::vocab,"input");
                if(j>=req.length[r])continue;
                auto key=(uint64_t(parent)<<32)|token;
                auto row=share?index.try_emplace(key,count).first->second:count;
                if(row==count){
                    ids[row]=token;
                    pos[row]=j;
                    plan.owner[row]=r*stride+j;
                    count++;
                }
                plan.node[r*stride+j]=row;
                parent=row;
            }
            leaf[r]=parent;
        }
        fill(ids+count,ids+256,0);
        fill(pos+count,pos+256,0);
#ifdef AIOS_LIVE_HEADS
        active=(count+15)/16*16;
#else
        active=(count+31)/32*32;
#endif
        memcpy(layout.contents,&plan,sizeof(plan));
    }
};
