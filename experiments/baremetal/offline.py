"""Offline code generation only. Compile the projection schedule for two LLVM targets."""
from pathlib import Path
import subprocess,sys
from hardware import HERE,load,need
from projection import Projection

def emit(g,directory,llvm):
    isa=g['isa']
    nvidia=g['vendor']=='nvidia'
    width=g['width']
    p=Projection(37,513,width)
    if nvidia:
        header='''#define KERNEL __attribute__((global))
#define LANE __nvvm_read_ptx_sreg_tid_x()
#define GROUP __nvvm_read_ptx_sreg_ctaid_x()
#define SYNC() asm volatile("bar.sync 0;" ::: "memory")
'''
        args=['-x','cuda','--cuda-device-only','-nocudainc','-nocudalib','--cuda-gpu-arch='+isa]
        suffix='.ptx'
    else:
        header='''#define KERNEL __kernel
#define LANE __builtin_amdgcn_workitem_id_x()
#define GROUP __builtin_amdgcn_workgroup_id_x()
#define SYNC() __builtin_amdgcn_s_barrier()
'''
        args=['-x','cl','--target=amdgcn-amd-amdhsa','-mcpu='+isa,'-nogpulib']
        suffix='.s'
    body=header+f'''
typedef unsigned uint;
extern "C" KERNEL void project(float* a) {{
    uint lane=LANE,r=GROUP;
    {('__attribute__((shared))' if nvidia else '__local')} volatile float tile[{width}];
    float sum=0;
    for(uint j=lane;j<{p.cols};j+={width}) sum+=a[j]*a[(r+1)*{p.cols}+j];
    tile[lane]=sum;
'''
    for n in p.stages():
        body+=f'    SYNC(); if(lane<{n}) tile[lane]=tile[lane]+tile[lane+{n}];\n'
    body+=f'    if(lane==0) a[{(p.rows+1)*p.cols}+r]=tile[0];\n}}\n'
    if not nvidia:
        body=body.replace(f'__local volatile float tile[{width}];','')
        body=body.replace('float* a)', 'float* a, __local volatile float* tile)')
        body=body.replace('extern "C" ','').replace('project(float*','project(__global float*')
    src=directory/(isa+'.cpp')
    src.write_text(body)
    target=src.with_suffix(suffix)
    command=[llvm/'clang',*args,'-O2','-Werror',src]
    subprocess.run([*command,'-S','-o',target],check=True)
    asm=target.read_text()
    need(all(s in asm for s in (['.entry project','bar.sync','st.global'] if nvidia else
                                 ['.amdhsa_kernel project','s_barrier','store_dword'])),'unexpected output')
    if not nvidia:
        subprocess.run([*command,'-c','-o',src.with_suffix('.o')],check=True)
    print('PASS offline',isa,suffix,'no device execution')

if __name__=='__main__':
    for gpu in load(HERE/'targets/simulation.toml')['gpu']:
        if gpu['vendor'] in ('nvidia','amd'):
            emit(gpu,Path(sys.argv[1]),Path(sys.argv[2]))
