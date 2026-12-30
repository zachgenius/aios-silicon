"""Confirm portable attention views and score elision also preserve the ARM64 guest."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'freestanding'))
from run_typed import Image
from build import HERE,check


def verify(package):
    original=Image(package)
    with TemporaryDirectory(dir='build/capture') as tmp:
        out=Path(tmp)/'guest'
        subprocess.run([sys.executable,'-B',HERE/'compile_guest.py','models/qwen3',out,
                        '--cache-views','--final-only'],check=True)
        candidate=Image(out)
        check(original.source==candidate.source and original.capacity==candidate.capacity==512,'control')
        text=''.join(f'Record {j}: {5*j%37} red, {2*j%13} blue.\n' for j in range(80))
        for length,count in [(1,3),(5,6),(32,8),(128,1),(449,64)]:
            ids=original.encode('The capital of Italy is' if length==5 else text)[:length]
            check(len(ids)==length,'prompt length')
            expected=original.request(ids,count)
            check(candidate.request(ids,count)==expected,'ARM64 response changed')
            print('PASS ARM64',length,count,'IDs and entire final row',flush=True)


if __name__=='__main__':
    verify(Path(sys.argv[1]))
