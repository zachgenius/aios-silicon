"""Confirm that the portable compiler reproduces the ARM64 model data and layout."""
from pathlib import Path
import json,re,subprocess,sys,tempfile
from compare import metadata,require

def layout(pkg):
    return dict(re.findall(r'constexpr size_t (\w+)=(\d+);',(pkg/'layout.h').read_text()))

def verify(root):
    for source in map(Path,['models/graphs/pythia70m','models/graphs/smollm2','models/qwen3']):
        prior=root/source.name
        with tempfile.TemporaryDirectory(dir='build/capture') as d:
            pkg=Path(d)/source.name
            subprocess.run([sys.executable,'-B','experiments/freestanding/compile_guest.py',
                            source,pkg,'--portable'],check=True)
            orig=metadata(prior)
            new=metadata(pkg)
            require(new['version']==2 and new['source']==orig['source'] and new['program']==orig['program']
                    and new['files']['data.bin']==orig['files']['data.bin'],'portable input')
            require(layout(pkg).items()<=layout(prior).items() and not (pkg/'launch').exists(),'layout')
            print('PASS portable',source,'identical weights, typed program and data offsets')

if __name__=='__main__':
    verify(Path(sys.argv[1]))
