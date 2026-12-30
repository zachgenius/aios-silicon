// Included inside Direct in the bounded and fused trial only.
void compact(size_t q,size_t k,size_t v){
    bind(0,w.data,inputs[0].off);bind(1,w.lut.row);bind(2,w.lut.ids);
    bind(4,w.data,q);bind(6,w.data,k);bind(7,w.data,v);
    dispatch(w.lut.gather,1024);
}
template<unsigned N>
void miss(unsigned slot,Pipe p,unsigned threads,size_t a,size_t b,size_t c,size_t y){
    bind(0,w.data,a);bind(1,w.data,b);
    if constexpr(N==3)bind(2,w.data,c);
    bind(4,w.data,y);
    [e setComputePipelineState:p];
    [e dispatchThreadgroupsWithIndirectBuffer:w.lut.ids indirectBufferOffset:slot*12
                      threadsPerThreadgroup:MTLSizeMake(min(threads,128u),1,1)];
}
void rotateStore(size_t q,size_t k,size_t v,size_t out,unsigned dest){
    check(z.start<=capacity-z.rows && z.start+z.rows<=z.cap,"rotary extent");
    params();bind(0,w.data,q);bind(1,w.data,k);bind(2,w.data,v);
    bind(4,w.data,out);bind(6,state(dest));bind(7,state(dest+1));bind(8,w.lut.rope);
    dispatch(w.lut.trig,z.rows*24*16);
}
