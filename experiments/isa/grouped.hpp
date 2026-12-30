// Optional extension of the strict linked worker. No runtime Metal source.
static constexpr size_t stride=stateBase-weights;
static_assert(weights+8*stride<=batch::base && stride%256==0);
Pipe linear[9][pipelines]={},ordinary[pipelines][8]={},put,attention,groupMerge;
Pipe small[3][pp::pipelines]={};
Buffer scratch;
bool submitTail=false;
unsigned partialStride=0,tailMode=0,groupWidth=4;
#include "group_dispatch.inc"

void loadGroups(const filesystem::path& root){
    string mode=getenv("AIOS_TAIL")?getenv("AIOS_TAIL"):"auto";
#ifdef AIOS_LONG_SCHEDULE
    check(width==16 && online.maxTotalThreadsPerThreadgroup>=queryThreads,"long schedule");
    fullSegments=strictPipe(device,root,"fullSegments",rowThreads);
    fprintf(stderr,"long schedule tile=%u product=%u short_limit=1024\n",queryThreads,productThreads);
#endif
    if(mode=="legacy")return;
    submitTail=mode=="submit";
    if(mode=="tile")tailMode=32;
    else if(mode=="auto" || submitTail)tailMode=16;
    else if(mode=="2" || mode=="4" || mode=="8")groupWidth=tailMode=stoul(mode);
    else check(false,"tail mode");
    check(width==16 && cacheBytes==4 && interval==1,"grouped ABI");
    partialStride=heads*(dim+2)*((span+15)/16)/4;
    size_t needed=8*partialStride*16;
    scratch=partial.length>=needed?partial:allocate(needed);
    bindGroups([&](NSString* name)->Pipe{
        return strictPipe(device,root,string("group_")+name.UTF8String,128);
    });
    if(tailMode>=16 && span>=tileRows){
        for(unsigned t=0;t<3;t++){
            for(unsigned i=0;i<pp::pipelines;i++)small[t][i]=pre[i];
            for(unsigned i:{2u,3u,4u,11u,13u,14u,19u})
                small[t][i]=strictPipe(device,root,"mini"+to_string(32u<<t)+"_"+to_string(i),128);
        }
    }
    fprintf(stderr,"compiled tail=%s group=%u\n",mode.c_str(),groupWidth);
}
void miniTile(Encoder e,unsigned start,unsigned rows,unsigned valid){
    check(start%tileRows==0 && (rows==32 || rows==64 || rows==128) &&
          start+rows<=span && valid && valid<=rows && projectionsReady() && planned[0],"small tile");
    Direct d{*this,e,{heads,kv,dim,span,start,rows,start+rows,0,0,0},valid};
    d.bind(5,error);
    d.mini(small[rows==32?0:rows==64?1:2],true);
}

// A later group reuses the previous scratch rows. Stage its IDs through
// the archived feedback dispatch in command order, never by concurrent CPU writes.
void encodeTail(Encoder e,const vector<unsigned>& ids,unsigned pos){
    check(pos<ids.size() && ids.size()-pos<32 && ids.size()<=span,"tail extent");
    while(pos<ids.size()){
        unsigned left=ids.size()-pos;
        unsigned n=left==5?5:min(4u,left);
        for(unsigned r=0;r<n;r++){
            unsigned next[2]={0,pos+r};
            [e setComputePipelineState:feed];
            [e setBytes:&ids[pos+r] length:4 atIndex:0];
            [e setBuffer:data offset:inputs[0].off+r*stride atIndex:1];
            [e setBuffer:data offset:inputs[1].off+r*stride atIndex:2];
            [e setBytes:next length:sizeof(next) atIndex:3];
            [e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        }
        if(n==1)encode(e,pos,1,true,true);
        else group(e,pos,n,true,true,n==left);
        pos+=n;
    }
}
