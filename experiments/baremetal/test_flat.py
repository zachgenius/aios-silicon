"""Exercise the flat serial image in disposable QEMU TCG before KVM."""
from pathlib import Path
import io,contextlib,os,subprocess,sys,tempfile,socket,time
from compare import ABI,metadata,require
from com1 import exchange


def check(root,pkg,provider=None):
    meta=metadata(pkg)
    frame=ABI.pack(1,1,0xffffffff,0,0,6471,*([0]*575))
    output=subprocess.run([root/'host',pkg/'data.bin'],input=frame,capture_output=True,check=True,
                          env=dict(os.environ,AIOS_THREADS='1')).stdout
    h=ABI.unpack_from(output)
    require(h[3:5]==(1,0) and len(output)==ABI.size+4*meta['vocab'],'native response')
    checksum=2166136261
    for v in output[ABI.size:]:
        checksum=((checksum^v)*16777619)&0xffffffff
    t=Path(os.environ.get('T','/usr'))
    tests=[(64,'max',b'AIOS ERROR map or read'),(3072,'qemu64',b'AIOS ERROR unsupported avx2 bundle')]
    if provider:
        tests.append((3072,'max',b'AIOS ERROR missing PCI disk'))
    for mem,cpu,error in tests+[(3072,'max',None)]:
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'uart'
            cmd=['qemu-system-x86_64','-L',str(t/'share/qemu'),'-bios',str(t/'share/seabios/bios-256k.bin'),
                 '-machine','q35,accel=tcg','-cpu',cpu,'-m',str(mem),'-smp','1','-nodefaults','-no-reboot',
                 '-display','none','-nic','none','-monitor','none','-serial',f'unix:{path},server=on,wait=on',
                 '-drive',f'if=none,id=boot,format=raw,readonly=on,file={root}/disk.img',
                 '-device','virtio-blk-pci,drive=boot,bootindex=1,romfile=']
            if provider and error!=b'AIOS ERROR missing PCI disk':
                cmd+=['-drive',f'if=none,id=weights,format=raw,readonly=on,file={provider}',
                      '-device','virtio-blk-pci,drive=weights,addr=7,disable-modern=on,romfile=']
            with subprocess.Popen(cmd) as p:
                try:
                    if error:
                        with socket.socket(socket.AF_UNIX) as port:
                            deadline=time.monotonic()+45
                            while not path.exists() and time.monotonic()<deadline:
                                time.sleep(.02)
                            port.connect(str(path))
                            port.settimeout(45)
                            buf=b''
                            while error not in buf:
                                data=port.recv(2048)
                                require(data and b'AIOS READY' not in data and len(buf)<32768,'negative boot')
                                buf+=data
                            print('PASS',mem,cpu,error.decode(),flush=True)
                    else:
                        markers=[]
                        log=io.StringIO()
                        with contextlib.redirect_stdout(log):
                            exchange(path,[b'1 1 4294967295 6471'],observe=markers.append)
                        lines=log.getvalue().splitlines()
                        steps=['LOADER','FLAT64','WEIGHTS','LOADED','READY'] if provider else ['LOADER','WEIGHTS','LOADED','FLAT64','READY']
                        require(markers==steps and
                                lines[2:]==[f'AIOS IDS {h[517]}',f'AIOS ROWCHECK {checksum}','AIOS DONE'],'guest response')
                        print('PASS TCG',markers,lines,flush=True)
                finally:
                    if p.poll() is None:
                        p.terminate()
                    p.wait(timeout=10)


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
