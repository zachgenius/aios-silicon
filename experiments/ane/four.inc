#include "multi.inc"
void inputAt(Encoder e,unsigned pos,unsigned q,unsigned row){
    unsigned next[2]={q,pos};
    [e setComputePipelineState:feed];
    [e setBuffer:candidate offset:0 atIndex:0];
    [e setBuffer:data offset:inputs[0].off+row*rowBytes atIndex:1];
    [e setBuffer:data offset:inputs[1].off+row*rowBytes atIndex:2];
    [e setBytes:next length:sizeof(next) atIndex:3];
    [e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
}
void verifyWindow(Encoder e,unsigned start){
    check(start+verifyRows<=span,"multi-row capacity");
    for(unsigned r=0;r<verifyRows;r++)inputAt(e,start+r,r,r);
    unsigned positions[verifyRows];
    for(unsigned r=0;r<verifyRows;r++)positions[r]=start+r;
    projectRows(e,positions);
    Direct d{*this,e,{},1};
    for(unsigned r=0;r<verifyRows;r++)d.choose(outputs[0].off+r*rowBytes);
    windows++;
}
// Separate correctness mode. Save all rows before the serial replay
// overwrites scratch. Re-execute the identical tentative input history.
template<class Finish,class Begin>
void auditWindow(unsigned start,unsigned j,batch::Tape* t,Finish finish,Begin begin){
    auto base=static_cast<unsigned char*>(data.contents)+outputs[0].off;
    auto bytes=outputs[0].n;
    vector<unsigned char> saved(verifyRows*bytes);
    unsigned choices[verifyRows];
    for(unsigned r=0;r<verifyRows;r++){
        memcpy(saved.data()+r*bytes,base+r*rowBytes,bytes);
        choices[r]=t->output[j+r];
    }
#ifdef AIOS_LEARNED
    auto feature=static_cast<unsigned char*>(data.contents)+calls[size(calls)-1].off[0];
    array<array<unsigned char,4096>,verifyRows> features;
    for(unsigned r=0;r<verifyRows;r++)memcpy(features[r].data(),feature+r*rowBytes,4096);
#endif
    t->count=j;
    for(unsigned r=0;r<verifyRows;r++){
        auto cmd=[queue commandBuffer];
        auto e=begin(cmd);
        inputAt(e,start+r,r,0);
        encode(e,start+r,1,true,true);
        finish(cmd,e);
        check(!memcmp(saved.data()+r*bytes,base,bytes),"multi-row logits mismatch");
        check(t->output[j+r]==choices[r],"multi-row choice mismatch");
#ifdef AIOS_LEARNED
        check(!memcmp(features[r].data(),feature,4096),"feature mismatch");
#endif
    }
#ifdef AIOS_LEARNED
    // Serial replay borrowed row zero. Restore it for the next draft.
    memcpy(feature,features[0].data(),4096);
#endif
}
