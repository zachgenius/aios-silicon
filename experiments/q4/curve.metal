// E225. A SIMD group consumes each Q8 block once for five through eight inputs.
kernel void eight_q8(device const uchar* w [[buffer(0)]],IN(x,1),OUT(y,2),CFG,IDX) {
    uint r=tid.x/32,l=tid.x%32,n=p.z,step=p.x==256?260:p.x;
    w+=r*(p.x/32)*34;
    float4 a=0,b=0;
    uint s5=min(5u,n-1)*step,s6=min(6u,n-1)*step,s7=min(7u,n-1)*step;
    #pragma clang loop unroll_count(4)
    for(uint j=l;j<p.x;j+=32,w+=34){
        float q=float(as_type<char>(w[2+l])),scale=fp(w);
        a+=float4(x[j],x[j+step],x[j+2*step],x[j+3*step])*q*scale;
        b+=float4(x[j+4*step],x[j+s5],x[j+s6],x[j+s7])*q*scale;
    }
    a=simd_sum(a);b=simd_sum(b);
    if(!l)for(uint k=0;k<4;k++){
        y[k*p.y+r]=a[k];
        if(k+4<n)y[(k+4)*p.y+r]=b[k];
    }
}
