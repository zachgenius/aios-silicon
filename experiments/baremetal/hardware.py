"""Strict compile target selection. Hardware inventory never implies driver access."""
import argparse
from pathlib import Path
import re
import tomllib

HERE=Path(__file__).resolve().parent
WIDE={'avx','avx2','f16c','fma'}

def need(value,message):
    if not value:
        raise ValueError(message)

def validate(p):
    required={'architecture','platform','features','memory_mib'}
    need(required<=p.keys()<=required|{'gpu','kernels','microarchitecture'},'target keys')
    arm=p['architecture']=='arm64'
    need((arm and p['platform']=='apple-hv') or
         (p['architecture']=='x86_64' and p['platform'] in ('linux','uefi')),'platform')
    baseline={'neon','fp16'} if arm else {'sse2'}
    f=p['features']
    need(type(f)==list and all(type(x)==str for x in f) and len(set(f))==len(f)
         and baseline<=set(f)<=baseline|(set() if arm else WIDE|{'avx512f'}),'CPU features')
    need('avx512f' not in f or WIDE<=set(f),'AVX-512 requires the complete AVX2 profile')
    need(not (set(f)&(WIDE-{'avx'})) or 'avx' in f,'AVX prerequisite')
    need(type(p['memory_mib'])==int and p['memory_mib']>0,'RAM')
    if 'microarchitecture' in p:
        need(p['microarchitecture']=='zen5' and 'avx512f' in f,'zen5 tuning requires AVX-512F')
    kernels=p.get('kernels',{})
    need(type(kernels)==dict and kernels.keys()<={'attention_peak','attention_rows','prefill','feedback','kv_tile'},'kernel keys')
    if 'kv_tile' in kernels:
        size=kernels['kv_tile']
        need(((type(size) is int and size==64) or size=='auto') and
             kernels.get('feedback')=='heads','kv_tile requires auto or 64 positions and feedback heads')
    if 'feedback' in kernels:
        need(kernels['feedback']=='heads' and kernels.get('prefill')=='avx512',
             'feedback heads require AVX-512 prefill')
    if 'attention_peak' in kernels:
        need('avx512f' in f and kernels['attention_peak'] in ('avx512','avx512-asm'),
             'attention_peak requires avx512 or avx512-asm on AVX-512F')
    if 'attention_rows' in kernels:
        need(type(kernels['attention_rows'])==int and kernels['attention_rows']==4
             and kernels.get('attention_peak')=='avx512',
             'attention_rows requires four rows and the avx512 peak kernel')
    if 'prefill' in kernels:
        need(kernels.get('attention_rows')==4 and kernels['prefill'] in ('avx512','avx512-asm'),
             'prefill requires avx512 or avx512-asm with four attention rows')
    ids=set()
    need(type(p.get('gpu',[]))==list,'gpu array')
    for g in p.get('gpu',[]):
        if type(g)==dict and g.get('access')=='unavailable':
            need(g.keys()=={'id','access','pci_vendor','pci_device'} and
                 all(type(g[k])==int and 0<=g[k]<=65535 for k in ('pci_vendor','pci_device')) and
                 type(g['id'])==str and re.fullmatch(r'[A-Za-z0-9_.-]+',g['id']) and
                 g['id'] not in ids,'PCI inventory')
            ids.add(g['id'])
            continue
        keys={'id','vendor','isa','memory','width','access'}
        need(type(g)==dict and keys<=g.keys()<=keys|{'capacity_mib'},'GPU keys')
        need(all(type(g[k])==str and re.fullmatch(r'[A-Za-z0-9_.-]+',g[k])
                 for k in keys-{'width'}),'device identifiers')
        need(g['id'] not in ids,'duplicate GPU')
        ids.add(g['id'])
        need(g['width'] in [8,16,32,64] and type(g['width'])==int,'width')
        need(g['memory'] in ('unified','dedicated'),'memory topology')
        need(('capacity_mib' in g)==(g['memory']=='dedicated') and
             type(g.get('capacity_mib',1))==int and g.get('capacity_mib',1)>0,'dedicated capacity')
        access=g['access']
        need(access=='simulation' or
             (access=='metal' and arm and g['vendor']=='apple') or
             (access=='vulkan-cpu' and p['platform']=='linux' and g['vendor']=='mesa'),'device access')
    return p

def load(path):
    return validate(tomllib.loads(Path(path).read_text()))

def select(p,arena=0):
    need(0<=arena<=p['memory_mib']*1048576-(128<<20),'arena plus 128 MiB firmware reserve')
    # OVMF needs a contiguous allocation. The q35 PCI hole splits RAM.
    if p['platform']=='uefi' and p['memory_mib']==3072:
        need(arena <= (1920<<20),'large q35 arena requires q35-large (6144 MiB)')
    if p['platform']=='uefi' and p['memory_mib'] in (6144,8192):
        # On both q35 profiles 2 GiB sits below the PCI hole. The largest
        # high-memory range measured by the firmware probe is the remainder.
        need(arena <= ((p["memory_mib"]-2048)<<20), "arena exceeds contiguous q35 high memory")
    if p['architecture']=='arm64':
        return 'neon'
    if 'avx512f' in p['features']:
        return 'avx512f'
    return 'avx2' if WIDE<=set(p['features']) else 'sse2'

def projection_schedule(p,choice):
    if choice!="auto":
        return choice
    if p is None or "avx512f" not in p["features"]:
        return "standard"
    return "zen5" if p.get("microarchitecture")=="zen5" else "register"


def attention_peak(p,attention):
    peak=p.get('kernels',{}).get('attention_peak','scalar')
    need(peak=='scalar' or attention=='shared','attention_peak requires shared attention')
    return peak

def attention_kernel(p,attention,projection=None):
    peak=attention_peak(p,attention)
    prefill=p.get('kernels',{}).get('prefill')
    if prefill:
        need(projection in ('register','zen5'),'prefill requires register projections')
        return 'avx512-prefill-asm' if prefill=='avx512-asm' else 'avx512-prefill'
    return 'avx512-rows' if p.get('kernels',{}).get('attention_rows')==4 else peak

def uart(path,memory_mib):
    # Only advertise extensions the startup code actually enabled.
    match=re.search(rb'AIOS EXIT_OK\r\nAIOS CPU ([a-z0-9 ]+)\r\n',Path(path).read_bytes())
    need(match,'no post-handoff CPU probe')
    features=match[1].decode().split()
    validate(dict(features=features,architecture='x86_64',platform='uefi',memory_mib=memory_mib))
    header=f'architecture = "x86_64"\nplatform = "uefi"\nmemory_mib = {memory_mib}\nfeatures = {features!r}\n'

    for i,(vendor,device) in enumerate(re.findall(rb'AIOS DISPLAY (\d+) (\d+)\r\n',Path(path).read_bytes().split(b'AIOS EXIT_OK')[0])):
        header+=f'\n[[gpu]]\nid = "display{i}"\naccess = "unavailable"\npci_vendor = {int(vendor)}\npci_device = {int(device)}\n'
    validate(tomllib.loads(header))
    return header

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('path',type=Path)
    cli.add_argument('--layout',type=Path)
    cli.add_argument('--peak-for',type=Path)
    cli.add_argument('--uart-memory-mib',type=int)
    args=cli.parse_args()
    if args.uart_memory_mib is not None:
        print(uart(args.path,args.uart_memory_mib),end='')
    else:
        p=load(args.path)
        size=0
        if args.layout:
            need(p['platform']=='uefi','UEFI profile required')
            size=int(re.search(r'constexpr size_t dataBytes=(\d+);',args.layout.read_text())[1])
        if args.peak_for:
            import json
            meta=json.loads(args.peak_for.read_text())
            print(attention_kernel(p,meta.get('attention'),meta.get('projection')))
        else:
            print(select(p,size))
