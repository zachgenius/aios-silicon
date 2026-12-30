"""Start a disposable virtual machine. The post-exit UART row must match the native engine."""
import argparse, os, re, subprocess, time
from pathlib import Path
from compare import ABI, LONG_ABI, require

def boot(root,pkg,req,cpu,negative,accel,probe,release,cores,without_nx=False):
    require(re.fullmatch(r'[a-zA-Z0-9_.+-]+',cpu),'CPU model')
    require(probe or (pkg and req),'model and request required')
    abi=ABI
    memory=3072
    if not probe:
        from hardware import load
        if (root/"target.toml").exists():
            requested=load(root/"target.toml")["memory_mib"]
            if requested in (6144,8192):
                memory=requested
        if req.stat().st_size==LONG_ABI.size:
            abi=LONG_ABI
        require(req.stat().st_size==abi.size,"request size")
    private=(root/"private-map").is_file()
    require(not private or (not release),"private test")
    require(not without_nx or (private and probe and accel=="tcg"),"NX rejection requires private TCG probe")
    tools=Path(os.getenv('T','/usr'))
    firmware=tools/'share/OVMF'
    cmd=['qemu-system-x86_64','-L',str(tools/'share/qemu'),'-machine','q35,accel='+accel,
         '-cpu',cpu+(",-nx" if without_nx else ""),'-m',str(memory),'-smp',f'cores={cores},sockets=1,threads=1','-nodefaults','-no-reboot','-display','none',
         '-nic','none','-monitor','none','-serial','stdio','-device','isa-debug-exit,iobase=0xf4,iosize=4',
         '-drive',f'if=pflash,format=raw,readonly=on,file={firmware}/OVMF_CODE_4M.fd',
         '-drive',f'if=pflash,format=raw,snapshot=on,file={firmware}/OVMF_VARS_4M.fd',
         '-drive',f'if=none,id=boot,format=raw,snapshot=on,file={root}/disk.img',
         '-device','virtio-blk-pci,drive=boot,bootindex=1,romfile=']
    if probe:
        cmd.extend(['-device','VGA,romfile='])
    print('boot',root,cpu,accel,flush=True)
    if release:
        # Release images halt after serial completion, without a test device.
        i=cmd.index('isa-debug-exit,iobase=0xf4,iosize=4')
        del cmd[i-1:i+1]
        uart_path=root/(cpu+'.uart')
        if uart_path.exists():
            raise FileExistsError(uart_path)
        cmd[cmd.index('stdio')]='file:'+str(uart_path)
        with subprocess.Popen(cmd) as child:
            try:
                deadline=time.monotonic()+600
                while time.monotonic()<deadline and child.poll() is None:
                    if uart_path.exists() and b'AIOS DONE' in uart_path.read_bytes():
                        break
                    time.sleep(.2)
            finally:
                if child.poll() is None:
                    child.terminate()
                child.wait(timeout=10)
        log=uart_path.read_bytes()
        print(log[log.find(b'AIOS LOADER'):])
        require(b'AIOS EXIT_OK' in log and b'AIOS DONE' in log,'release handoff')
        line=re.search(rb'AIOS IDS([ 0-9]+)\r\n',log)
        require(line,'release result')
        native=subprocess.run([root/'host',pkg/'data.bin'],input=req.read_bytes(),capture_output=True,check=True)
        h=abi.unpack_from(native.stdout)
        require(h[4]==0 and list(map(int,line[1].split()))==list(h[-64:][:h[3]]),'release IDs')
        print('PASS release without debug device')
        return
    try:
        p=subprocess.run(cmd,stdout=subprocess.PIPE,timeout=600)
    except subprocess.TimeoutExpired as e:
        print((e.stdout or b'')[:600])
        raise
    log=p.stdout
    output=root/(cpu+("-no-nx" if without_nx else "")+".uart")
    output.write_bytes(log)
    print(log.split(b'AIOS ROW')[0][-400:],p.returncode,flush=True)
    if without_nx:
        require(p.returncode==5 and b'AIOS ERROR nx required\r\n' in log and b'AIOS EXIT_OK' not in log,
                'expected refusal before exit')
        print("PASS missing NX refused before handoff")
        return
    require(b'AIOS EXIT_OK\r\nAIOS CPU sse2' in log,'handoff')
    if private and not negative:
        require(re.search(rb"AIOS CPU [a-z0-9 ]+\r\nAIOS PRIVATE [1-9]\d* [1-9]\d*\r\nAIOS RECOVERED UD 6\r\n",log),
                "missing private CPU state readback")
    if cores>1 and not negative:
        require(f'AIOS TEAM {cores}\r\n'.encode() in log,'workers')
    if probe:
        from hardware import uart
        require(p.returncode==1 and b'AIOS PROBE DONE' in log,'probe failed')
        target=uart(root/(cpu+'.uart'),3072)
        (root/(cpu+'.toml')).write_text(target)
        print(target)
        return
    if negative:
        require(p.returncode==5 and b'AIOS ERROR unsupported avx2 bundle' in log and b'AIOS INFER' not in log,'feature gate')
        print('PASS refused incompatible CPU')
        return
    require(p.returncode==1 and b'AIOS INFER' in log,'qemu test exit')
    m=re.search(rb'AIOS IDS([ 0-9]+)\r\nAIOS ROW (\d+)\r\n',log)
    require(m,'serial frame')
    ids=list(map(int,m[1].split()))
    result=subprocess.run([root/'host',pkg/'data.bin'],input=req.read_bytes(),capture_output=True,check=True).stdout
    head=abi.unpack_from(result)
    row=result[abi.size:]
    require(head[4]==0 and ids==list(head[-64:][:head[3]]) and ids,'greedy trajectory')
    require(int(m[2])==len(row) and log[m.end():]==row+b'\r\nAIOS DONE\r\n','complete final logits')
    print('PASS post-exit tokens',ids,'identical row bytes',len(row),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    for name in ('pkg','req'):
        cli.add_argument(name,type=Path,nargs='?')
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--probe',action='store_true')
    mode.add_argument('--release',action='store_true')
    cli.add_argument('--cores',type=int,choices=[1,2,4,8],default=1)
    cli.add_argument('--cpu',default='qemu64')
    mode.add_argument('--negative',action='store_true')
    cli.add_argument('--without-nx',action='store_true',help="require refusal of a private probe without NX")
    cli.add_argument('--accel',choices=['tcg','kvm'],default='tcg')
    boot(**vars(cli.parse_args()))
