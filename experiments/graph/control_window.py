"""Independent llama.cpp check of the exact recorded 4K and 32K requests."""
import hashlib
import json
from pathlib import Path
import subprocess
from test_window import prompt,record,check
from perf_window import idle_required


def main():
    root=Path("build/capture/perf")
    with (root/"compare.gguf").open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    check(digest=="0e5694b8d66c308be7ddb68a052acf3ede5151db6d4a2ef9879305d3b04ee89f","control weights")
    print("verified BF16 control",digest)
    data=Path("results/2026-12-23-graph-window-perf.txt").read_text()
    check("Clean working tree" in data and data.endswith("Suite exit=0\n"),"native trace")
    refs=[json.loads(s[7:]) for s in data.splitlines() if s.startswith("sample ")]
    idle_required()
    log=root/"external-long.log"
    with log.open("w") as out,subprocess.Popen([root/"external-long"],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=out,text=True) as p:
        for trial,n in enumerate((4096,4096,32768)):
            ids=prompt(n)
            sha=hashlib.sha256(record(ids,12)).hexdigest()
            check(f"input sha256 {sha}" in data,"prompt drift")
            print("start",trial,n,sha,flush=True)
            print(12,n,*ids,file=p.stdin,flush=True)
            fields=p.stdout.readline().split()
            check(len(fields)==14,"external generation")
            first,total=map(float,fields[:2])
            got=list(map(int,fields[2:]))
            observed=[r["ids"] for r in refs if r["n"]==n]
            check(len(observed)>=2,"missing reference")
            print("llama.cpp",trial,n,"first_ms",first,"ms",total,"prompt_tps",round(n*1000/first,2),
                  "decode_tps",round(11000/(total-first),2),"IDs",got,
                  "agreement",sum(x==y for x,y in zip(got,observed[0])),"of 12")
            check(len(got)==12 and 0<first<total,"response")
        p.stdin.close()
        check(p.wait(timeout=60)==0,"llama.cpp")
    info=log.read_text()
    for s in info.splitlines():
        if any(k in s for k in ["offloaded","KV buffer size","n_ctx      ","n_ubatch","flash_attn","K ("]):
            print(s[:200])
    check("offloaded 29/29" in info,"control placement")
    idle_required()
    print("PASS external run and offload, review token agreement separately")


if __name__=="__main__":
    main()
