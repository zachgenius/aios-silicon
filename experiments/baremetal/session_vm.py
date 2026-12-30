"""One bounded COM1 session in a disposable q35 VM. No network or host drives."""
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import re
import select
import subprocess
import time
from compare import require

NONE = 0xffffffff


def command(disk, weights, cores, *, accel="tcg", cpu="qemu64", firmware=None, memory_mib=3072):
    if firmware is None:
        firmware = Path(os.environ.get("T", "/usr")) / "share/OVMF"
    require(cores in (1,2,4) and accel in ("tcg","kvm"),"VM profile")
    require(memory_mib in (3072,6144,8192), "VM memory")
    for path in ((disk,) if weights is None else (disk,weights)):
        require(path.is_file() and "," not in str(path),"expected regular VM image")
    require((disk if weights is None else weights).stat().st_size%512==0,"sector padding")
    cmd = ["qemu-system-x86_64","-machine","q35,accel="+accel,"-cpu",cpu,"-m",str(memory_mib),
            "-smp",f"cores={cores},sockets=1,threads=1","-nodefaults","-no-reboot","-display","none",
            "-nic","none","-monitor","none","-chardev","stdio,id=uart,signal=off","-serial","chardev:uart","-device","isa-debug-exit,iobase=0xf4,iosize=4",
            "-drive",f"if=pflash,format=raw,readonly=on,file={firmware}/OVMF_CODE_4M.fd",
            "-drive",f"if=pflash,format=raw,snapshot=on,file={firmware}/OVMF_VARS_4M.fd"]
    if weights is None:
        return cmd+["-drive",f"if=none,id=boot,format=raw,readonly=on,file={disk}",
                    "-device","virtio-blk-pci,drive=boot,bootindex=1,addr=0x7,disable-modern=on,romfile="]
    return cmd+["-drive",f"if=none,id=boot,format=raw,snapshot=on,file={disk}",
            "-device","virtio-blk-pci,drive=boot,bootindex=1,romfile=",
            "-drive",f"if=none,id=weights,format=raw,readonly=on,file={weights}",
            "-device","virtio-blk-pci,drive=weights,addr=0x7,disable-modern=on,romfile="]


class Session:
    def __init__(self, cmd):
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.pending = b""
        self.count = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=10)
        self.proc.stdin.close()
        self.proc.stdout.close()

    def until(self, marker, timeout=120):
        end = time.monotonic()+timeout
        while marker not in self.pending:
            require(len(self.pending)<65536, "serial overflow")
            if not select.select([self.proc.stdout], [], [], max(0,end-time.monotonic()))[0]:
                raise TimeoutError(repr(self.pending[-300:]))
            chunk = os.read(self.proc.stdout.fileno(),4096)
            require(chunk, "guest exited "+repr(self.pending[-300:]))
            self.pending += chunk
        head, self.pending = self.pending.split(marker,1)
        return head+marker

    def start(self, cores):
        log = self.until(b"AIOS READY\r\n")
        require(re.search(rb"AIOS EXIT_OK\r\nAIOS CPU sse2[ a-z0-9]*\r\nAIOS PRIVATE \d+ \d+\r\n"
                          rb"AIOS RECOVERED UD 6\r\nAIOS WEIGHTS\r\nAIOS LOADED\r\nAIOS VERIFIED CRC32\r\n"
                          +f"AIOS TEAM {cores}\r\nAIOS READY\r\n".encode(),log),"incomplete handoff "+repr(log[-300:]))
        return log[log.index(b"AIOS EXIT_OK"):].decode()

    def send(self, line, cancel=False, timeout=120):
        require(self.count<32,"session limit")
        self.proc.stdin.write(line.encode()+b"\n"+(b"\x03" if cancel else b""))
        self.count += 1
        marker = b"AIOS DONE\r\n" if self.count==32 else b"AIOS READY\r\n"
        try:
            return self.until(marker,timeout)
        except KeyboardInterrupt:
            self.proc.stdin.write(b"\x03")
            return self.until(marker)

    def request(self, ids, limit, eos=NONE, cancel=False):
        # Extended single-row prefill can stream several TiB of weights.
        wait = 600 if len(ids)+limit-1>512 else 120
        log = self.send(" ".join(map(str,[len(ids),limit,eos,*ids])), cancel, wait)
        timing = re.search(rb"AIOS TICKS (\d+) (\d+)\r\n",log)
        require(timing,"no inference timing "+repr(log))
        ticks = int(timing[1])<<32 | int(timing[2])
        if cancel:
            require(b"AIOS CANCELLED\r\n" in log and b"AIOS IDS" not in log,"cancellation")
            return None
        match = re.search(rb"AIOS IDS([ 0-9]+)\r\nAIOS ROWCHECK (\d+)\r\n",log)
        require(match,"inference failed "+repr(log))
        out = list(map(int,match[1].split()))
        require(0<len(out)<=limit and (len(out)==limit or out[-1]==eos) and eos not in out[:-1],"feedback")
        result=dict(ids=out, checksum=int(match[2]), ticks=ticks)
        first=re.search(rb"AIOS FIRST (\d+) (\d+)\r\n",log)
        if first:
            result["first"]=int(first[1])<<32 | int(first[2])
        return result

    def text(self, data, limit, eos=NONE, cancel=False):
        require(isinstance(data,bytes) and 0<len(data)<=64,"text request requires 1 to 64 UTF-8 bytes")
        require(type(limit) is int and 1<=limit<=64 and type(eos) is int and 0<=eos<=NONE,"invalid text limits")
        frame=[(1<<31)|len(data),limit,eos,*data]
        log=self.send(" ".join(map(str,frame)),cancel)
        if b"AIOS REJECT" in log:
            require(b"AIOS TEXT" not in log and b"AIOS IDS" not in log,"rejected frame payload")
            raise ValueError("guest rejected text, token limit or context length")
        if b"AIOS CANCELLED" in log:
            require(b"AIOS TEXT" not in log and b"AIOS IDS" not in log,"cancelled frame payload")
            return None
        match=re.search(rb"AIOS IDS([ 0-9]+)\r\nAIOS ROWCHECK (\d+)\r\nAIOS TEXT ([0-9a-f]+)\r\n",log)
        require(match and not cancel,"guest text response")
        ids=list(map(int,match[1].split()))
        require(0<len(ids)<=limit and (len(ids)==limit or ids[-1]==eos) and eos not in ids[:-1],
                "text feedback")
        return dict(ids=ids,checksum=int(match[2]),data=bytes.fromhex(match[3].decode()))

    def solve(self, ids, goal, plan, cancel=False, *, text=False):
        require(type(goal) is int and 0<=goal<=NONE,"search goal")
        require(not text or (isinstance(ids,bytes) and 0<len(ids)<=64),"expected 1 to 64 UTF-8 bytes")
        length = len(ids) | (1<<31 if text else 0)
        log = self.send(" ".join(map(str,[length,0,goal,*ids])),cancel,timeout=600)
        match = re.search(rb"AIOS SEARCH (verified|limit|unsat|cancelled) (\d+) (\d+) (\d+)([ 0-9]*)\r\n",log)
        require(match,"search failed "+repr(log[-180:]))
        status = match[1].decode()
        nodes,evaluations,rollbacks = map(int,match.groups()[1:4])
        output = list(map(int,match[5].split()))
        require(rollbacks<=nodes<=plan["max_nodes"] and 1<=evaluations<=plan["max_nodes"]
                and (status!="limit" or nodes==plan["max_nodes"]),"search work")
        if status=="verified":
            require(len(output)==len(plan["coefficients"]) and all(t in plan["tokens"] for t in output),
                    "search path")
            values = [plan["values"][plan["tokens"].index(t)] for t in output]
            require(sum(c*v for c,v in zip(plan["coefficients"],values,strict=True))==goal,"bad witness")
        else:
            require(not output,"unverified output")
        result=dict(status=status,nodes=nodes,evaluations=evaluations,rollbacks=rollbacks,ids=output)
        if text:
            data=re.search(rb"AIOS TEXT ([0-9a-f]+)\r\n",log)
            require(bool(data)==(status=="verified"),"unexpected search text output")
            if data:
                result["text"]=bytes.fromhex(data[1].decode()).decode("utf8",errors="replace")
        return result

    def finish(self):
        if self.count<32:
            self.proc.stdin.write(b"0\n")
            self.until(b"AIOS DONE\r\n")
        require(self.proc.wait(timeout=10)==1,"QEMU completion")


@contextmanager
def weight_disk(pkg):
    """Expose a read-only provider with complete sectors without changing data.bin."""
    import shutil
    import tempfile
    data=pkg/"data.bin"
    if data.stat().st_size%512==0:
        yield data
        return
    with tempfile.TemporaryDirectory() as tmp:
        padded=Path(tmp)/"padded.img"
        shutil.copyfile(data,padded)
        with padded.open("ab") as f:
            f.write(bytes(-f.tell()%512))
        yield padded


def interact(pkg, index, args):
    import json
    import sys
    single = index["kind"]=="machine"
    meta = index["model"] if single else json.loads((pkg/"guest.json").read_text())
    vocab = meta["vocab"]
    require(1 <= args.tokens <= 64 and (args.eos==NONE or 0<=args.eos<vocab), "token limit or EOS")
    guest_text=single and "guest_text" in index and not args.raw_ids
    if not args.raw_ids and not guest_text:
        from tokenizers import Tokenizer
        if single:
            from machine_image import embedded_tokenizer
            tok = Tokenizer.from_str(embedded_tokenizer(pkg,index).decode())
        else:
            tok = Tokenizer.from_file(str(pkg/"tokenizer.json"))
    cpu = "host" if args.accel=="kvm" else ("max" if index["isa"] in ("avx2","avx512f") else "qemu64")
    with (nullcontext(None) if single else weight_disk(pkg)) as data:
        cmd = command(pkg if single else pkg/"vm/disk.img", data, args.cores, accel=args.accel, cpu=cpu,
                      memory_mib=index["profile"]["memory_mib"])
        with Session(cmd) as guest:
            print(guest.start(args.cores),file=sys.stderr,end="",flush=True)
            while guest.count < 32:
                try:
                    line = input()
                except (EOFError,KeyboardInterrupt):
                    break
                if not line:
                    break
                try:
                    if guest_text:
                        if args.goal is not None:
                            result=guest.solve(line.encode("utf8"),args.goal,index["search"],text=True)
                            print(json.dumps(result,ensure_ascii=False),flush=True)
                            continue
                        reply=guest.text(line.encode("utf8"),args.tokens,args.eos)
                        if reply is None:
                            print("cancelled",file=sys.stderr)
                        else:
                            print(reply["data"].decode("utf8",errors="replace"),flush=True)
                        continue
                    ids = json.loads(line) if args.raw_ids else tok.encode(line,add_special_tokens=False).ids
                    goal = None
                    count = args.tokens
                    if isinstance(ids,dict):
                        require("search" in index and set(ids)=={"ids","goal"} and
                                type(ids["goal"]) is int and 0<=ids["goal"]<=NONE,"search request")
                        ids,goal = ids["ids"],ids["goal"]
                        count = len(index["search"]["coefficients"])
                    require(isinstance(ids,list) and ids and len(ids)+count-1<=meta["capacity"]
                            and all(type(x) is int and 0<=x<vocab for x in ids), "prompt length or ID")
                except ValueError as e:
                    print(f"rejected: {e}",file=sys.stderr)
                    continue
                if goal is not None:
                    print(json.dumps(guest.solve(ids,goal,index["search"])),flush=True)
                    continue
                result = guest.request(ids,args.tokens,args.eos)
                if result is None:
                    print("cancelled",file=sys.stderr)
                    continue
                output = result["ids"]
                require(all(x<vocab for x in output),"invalid output ID")
                print(json.dumps(output) if args.raw_ids else tok.decode(output,skip_special_tokens=False),flush=True)
            guest.finish()
