"""Exchange pre-tokenized request lines with one bounded guest session."""
import argparse
from pathlib import Path
import socket
import sys
import time


def exchange(path,requests,*,profile_start=None,follow=None,observe=None):
    if not 1<=len(requests)<32:
        raise ValueError('supply 1 to 31 lines')
    with socket.socket(socket.AF_UNIX) as port:
        deadline=time.monotonic()+45
        while True:
            try:
                port.connect(str(path))
                break
            except (FileNotFoundError,ConnectionRefusedError):
                if time.monotonic()>=deadline:
                    raise
                time.sleep(.03)
        port.settimeout(60)
        with port.makefile('rb') as reader:
            def receive():
                line=reader.readline(4096)
                if not line or len(line)==4096 or b'AIOS ERROR' in line:
                    raise RuntimeError(repr(line[:100]))
                return line.strip()
            while True:
                row=receive()
                if observe:
                    for marker in ('LOADER','WEIGHTS','LOADED','FLAT64','EXIT_OK','READY'):
                        if row.endswith(('AIOS '+marker).encode()):
                            observe(marker)
                if row==b'AIOS READY':
                    break
                if time.monotonic()>=deadline:
                    raise TimeoutError('startup')
            if profile_start is not None:
                print('BOOT_US',(time.monotonic_ns()-profile_start)//1000,flush=True)
            def pending():
                yield from requests
                if follow is not None:
                    for _ in range(31-len(requests)):
                        frame=follow()
                        if frame is None:
                            break
                        yield frame
            for request in pending():
                if not request or b'\n' in request or len(request)>=6000:
                    raise ValueError('request line')
                sent=time.monotonic_ns()
                delivered=None
                port.sendall(request+b'\n')
                start=None
                while True:
                    line=receive()
                    now=time.monotonic_ns()
                    if line==b'AIOS READY':
                        if profile_start is not None:
                            if delivered is None:
                                raise RuntimeError('missing response')
                            # Transport and framing are included in these bounds.
                            print('OVERHEAD_US',(start-sent)//1000,(now-delivered)//1000,flush=True)
                        break
                    if line==b'AIOS INFER':
                        start=now
                    elif line.startswith(b'AIOS IDS '):
                        if start is None:
                            raise RuntimeError('missing start')
                        delivered=now
                        print('INFER_US',(now-start)//1000,flush=True)
                    elif line==b'AIOS DONE':
                        raise RuntimeError('unexpected session end')
                    print(line.decode('ascii'),flush=True)
            port.sendall(b'0\n')
            if receive() or receive()!=b'AIOS DONE':
                raise RuntimeError('completion')
            print('AIOS DONE',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('socket',type=Path)
    exchange(parser.parse_args().socket,[line.rstrip(b'\r\n') for line in sys.stdin.buffer])
