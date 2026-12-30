
// Only invoked via a range authorized by the interpreter. The suspended
// instruction determines the four vocabulary rows, including for branches.
kernel void score4(device const ushort4* w [[buffer(0)]],
                   device const float4* x [[buffer(1)]],
                   device float* logits [[buffer(2)]],
                   constant Image& program [[buffer(3)]],
                   device const State& s [[buffer(4)]],
                   constant uint2& shape [[buffer(5)]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint k [[simdgroup_index_in_threadgroup]]) {
    if (s.status!=Running || !s.waiting || !s.pc || s.pc>program.length || k>=4) return;
    Instruction ins=program.code[s.pc-1];
    if (ins.op!=op_score || ins.b+1!=s.waiting || ins.c+4>program.inputs) return;
    uint row=s.args[ins.c+k];
    if (row>=shape.y) return;
    // Duplicate token IDs are legal. Only the first group writes the score.
    for (uint j=0;j<k;++j) if (s.args[ins.c+j]==row) return;
    float sum=0;
    for (uint j=lane;j<shape.x;j+=32)
        sum+=dot(as_type<float4>(uint4(w[row*shape.x+j])<<16),x[j]);
    sum=simd_sum(sum);
    if (!lane) logits[row]=sum;
}
