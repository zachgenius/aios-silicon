"""One row per workgroup, strip-mined input, binary reduction and explicit barriers."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import struct
from hardware import load,need

@dataclass(frozen=True)
class Projection:
    rows:int
    cols:int
    lanes:int

    def stages(self):
        stride=self.lanes//2
        while stride:
            yield stride
            stride//=2

    def simulate(self,data):
        results=[]
        for r in range(self.rows):
            tile=[0.0]*self.lanes
            seen=set()
            for lane in range(self.lanes):
                for j in range(lane,self.cols,self.lanes):
                    need(j not in seen,'overlapping reads')
                    seen.add(j)
                    tile[lane]+=data[j]*data[(r+1)*self.cols+j]
            need(len(seen)==self.cols,'tail')
            for n in self.stages():
                tile=[tile[i]+tile[i+n] for i in range(n)]
            results.append(tile[0])
        return results

    def shader(self,metal):
        w=self.lanes
        if metal:
            source=f'''#include <metal_stdlib>
using namespace metal;
kernel void project(device float* a [[buffer(0)]], uint lane [[thread_index_in_threadgroup]],
                     uint3 group [[threadgroup_position_in_grid]]) {{
    threadgroup float tile[{w}];
    uint r=group.x;
'''
            barrier='threadgroup_barrier(mem_flags::mem_threadgroup);'
        else:
            source=f'''#version 450
layout(local_size_x={w}) in;
layout(std430,binding=0) buffer Data {{ float a[]; }};
shared float tile[{w}];
void main() {{
    uint lane=gl_LocalInvocationIndex, r=gl_WorkGroupID.x;
'''
            barrier='barrier();'
        source+=f'''    float s=0.0;
    for(uint j=lane;j<{self.cols}u;j+={w}u) s+=a[j]*a[(r+1u)*{self.cols}u+j];
    tile[lane]=s;
'''
        for n in self.stages():
            source+=f'    {barrier}\n    if(lane<{n}u) tile[lane]+=tile[lane+{n}u];\n'
        return source+f'    if(lane==0u) a[{(self.rows+1)*self.cols}u+r]=tile[0];\n}}\n'

def emit(profile,dst):
    p=load(profile)
    for g in p.get('gpu',[]):
        if g['access']=='unavailable':
            continue
        w=g['width']
        for k in (1,w-1,w,w+1,513):
            sched=Projection(37,k,w)
            # Small integer-valued floats give exact arithmetic on every reduction tree.
            data=[float((i*17+i//9)%23-11) for i in range((sched.rows+1)*k)]
            expected=[sum(x*y for x,y in zip(data[:k],data[j:j+k]))
                      for j in range(k,len(data),k)]
            need(sched.simulate(data)==expected,'reduction')
            if k==513:
                prefix=dst/g['id']
                packed=lambda a:struct.pack(f'<{len(a)}f',*a)
                initial=packed(data+[999999]*sched.rows)
                need(len(initial)<=g.get('capacity_mib',p['memory_mib'])*1048576,'GPU storage')
                for ext,blob in [('in',initial),('expected',packed(data+expected)),
                                 ('comp',sched.shader(False).encode()),('metal',sched.shader(True).encode())]:
                    Path(f'{prefix}.{ext}').write_bytes(blob)
        print('PASS simulator',g['id'],'width',w,'5 shapes x 37 rows')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('profile',type=Path)
    parser.add_argument('dst',type=Path)
    emit(**vars(parser.parse_args()))
