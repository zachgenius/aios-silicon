"""E324. Rebuild the normal host with the capture hooks compiled out."""
import tempfile
from pathlib import Path
import subprocess
from layer_plan import load_plan,digest,check
from continuation import CONTROL
from test_window import prompt,record
from wide_check import cache,invoke
from cost_review import logits,active
import numpy as np


def main():
    root,_,_ = load_plan()
    wire = record(prompt(4096),32)
    check(digest(wire)==CONTROL,"prompt")
    with tempfile.TemporaryDirectory(dir="build/isa") as d:
        tmp = Path(d)
        for path in root.iterdir():
            if path.suffix in (".archive",".metallib") or path.name=="data.bin":
                (tmp/path.name).symlink_to(path.resolve())
        exe = tmp/"window"
        subprocess.run(["xcrun","clang++","-std=c++20","-fobjc-arc","-O2","-ffp-contract=off",
                        "-Wl,-dead_strip","-framework","Foundation","-framework","Metal","-iquote",root,
                        Path(__file__).with_name("bound.mm"),"-o",exe],check=True,timeout=120)
        print("rebuilt host",digest(exe.read_bytes()))
        scores,_ = invoke(tmp,"scores",wire)
        check(digest(scores)==logits and cache(tmp,wire,946634752)==active,"ordinary host")
        ids = np.frombuffer(scores,"<f4").reshape(32,-1).argmax(axis=1).tolist()
        output,_ = invoke(tmp,"generate",wire)
        fields = list(map(bytes.decode,output.split()))
        check(fields[:3]==["4096","32","9"] and list(map(int,fields[7:]))==ids,"autonomous generation")
        stop,_ = invoke(tmp,"eos",wire[:8]+ids[0].to_bytes(4,"little")+wire[8:])
        check(stop.split()[1]==b"1" and int(stop.split()[7])==ids[0],"EOS")
        for n,k in ((32769,1),(4096,65)):
            result = subprocess.run([exe,"generate"],input=record([1]*n,k),capture_output=True,timeout=10)
            check(result.returncode==1 and not result.stdout and b"request bounds" in result.stderr,"caps")
        print("PASS ordinary build, scores",logits,"KV",active,"greedy history, immediate EOS and request caps")


if __name__=="__main__":
    main()
