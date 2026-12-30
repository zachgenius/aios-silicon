"""E134. Record the concrete user-space interface, separately from ALU selection."""
from pathlib import Path
import subprocess
from probes import check


def run(*args):
    return subprocess.check_output(args,text=True).strip()


sdk=Path(run("xcrun","--sdk","macosx","--show-sdk-path"))
print("SDK",sdk.name)
headers=sdk/"System/Library/Frameworks/Metal.framework/Headers"
for name,signature in [
    ("Device","MTLPipelineOptionFailOnBinaryArchiveMiss API_"),
    ("Device","newBinaryArchiveWithDescriptor:("),
    ("CommandQueue",")commandBuffer;"),
    ("ComputeCommandEncoder",")dispatchThreads:"),
    ("CommandBuffer",")commit;"),
    ("4Archive",")newComputePipelineStateWithDescriptor:"),
    ("4ComputeCommandEncoder",")dispatchThreads:"),
]:
    p=headers/("MTL"+name+".h")
    lines=p.read_text().splitlines()
    first=next(i for i,line in enumerate(lines) if signature in line)
    print(p.name,first+1,lines[first].strip())
libs=run("otool","-L","build/isa/probe")
print(libs)
check("/Metal.framework/" in libs,"missing Metal")
print("PASS Metal submission dependency confirmed. Independent submission untested.")
