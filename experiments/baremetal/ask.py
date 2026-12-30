"""Run one bounded batch on an explicitly selected, stopped AIOS Proxmox VM."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess

from hardware import need

# Send only a short-lived controller over SSH. The model stays in the guest.
# Strictly require the tested disk layout. Never attach or remove storage.
CONTROLLER = r'''
import json,subprocess

def follow():
    # The client sends exactly one line after each completed response. Bound
    # even a partial line so the guest is released if the producer disconnects.
    import os,select
    deadline=time.monotonic()+5
    frame=bytearray()
    while len(frame)<6000:
        remaining=deadline-time.monotonic()
        if remaining<=0 or not select.select([0],[],[],remaining)[0]:
            raise TimeoutError('live input timeout')
        chunk=os.read(0,6000-len(frame))
        if not chunk and not frame:
            return None
        if not chunk:
            raise ValueError('truncated request')
        frame.extend(chunk)
        if frame.endswith(b'\n'):
            return bytes(frame[:-1])
    raise ValueError('live frame too long')

def run_vm(vmid):
    def qm(action,*args):
        return subprocess.check_output(['qm',action,vmid,*args],text=True,timeout=60).strip()
    def config():
        return dict(line.split(': ',1) for line in qm('config').splitlines() if ': ' in line)
    requests,batch4,verify4,defer_head,profile,*options=json.loads(sys.stdin.readline())
    cold=profile=='cold'
    def mark(name):
        if cold:
            print('STAMP',name,time.monotonic_ns(),flush=True)
    if cold:
        mark('controller')
    if len(options)>3 or any(type(x) is not bool for x in options):
        raise ValueError('session options')
    live,flat,reader=(options+[False]*3)[:3]
    if reader and not flat:
        raise ValueError("reader requires flat boot")
    if live and (len(requests)!=1 or batch4 or profile):
        raise ValueError('live session')
    if flat and (batch4 or verify4 or defer_head):
        raise ValueError('flat image mode')
    # Single-token prompts need no prefill tiling. Batch mode shares decode projections.
    tiled=live or any(int(line.split()[0])>1 for line in requests)
    slot,disk=('virtio7','8') if tiled else ('virtio6','7')
    if reader:
        slot,disk='virtio14','15'
    elif flat:
        slot,disk='virtio12','13'
    elif batch4:
        slot,disk='virtio9','10'
    elif defer_head:
        slot,disk='virtio11','12'
    elif verify4:
        slot,disk='virtio10','11'
    def ensure(ok):
        if not ok:
            raise RuntimeError('expected the stopped four-core AIOS VM with the matching serial image')
    c=config()
    mark("config")
    ensure(c.get('name')=='aios-baremetal' and c.get('boot')=='order=virtio4' and
           c.get('serial0')=='socket' and c.get('cores')=='4' and c.get('kvm')=='1' and
           c.get(slot,'').split(',')[0]=='local-lvm:vm-'+vmid+'-disk-'+disk and
           not any(k.startswith(('net','hostpci')) for k in c) and qm('status')=='status: stopped')
    mark("checked")
    if reader:
        provider=c.get('virtio12','').split(',')
        ensure(provider[0]=='local-lvm:vm-'+vmid+'-disk-13' and 'ro=1' in provider and
               'size=1165224K' in provider and 'size=1028K' in c[slot].split(','))
    if flat:
        ensure(c.get('bios')=='ovmf' and c.get('sockets')=='1'
               and 'ro=1' in c[slot].split(',') and c.get('onboot')=='0')
    if profile or flat:
        ensure(c.get('memory')=='3072' and c.get('cpu')=='host' and c.get('machine')=='q35'
               and slot in ('virtio7','virtio11','virtio12','virtio14'))
    if defer_head:
        ensure('ro=1' in c[slot].split(','))
    lines=[x.encode('ascii') for x in requests]
    firmware=['--bios','seabios'] if flat else []
    qm('set','--boot','order='+slot,*firmware)
    try:
        started=time.monotonic_ns() if profile else None
        mark('start')
        qm('start')
        try:
            mark('launched')
            exchange(Path('/run/qemu-server')/(vmid+'.serial0'),lines,profile_start=started,follow=follow if live else None,observe=mark if cold else None)
            mark("end")
        finally:
            if qm('status')=='status: running':
                qm('stop')
    finally:
        ensure(qm('status')=='status: stopped')
        after=config()
        ensure(after.get('boot')=='order='+slot and (not flat or after.get('bios')=='seabios'))
        restore=['--bios',c['bios']] if flat else []
        qm('set','--boot',c['boot'],*restore)
    mark('restored')

run_vm(sys.argv[1])
'''

def remote_command(ssh,vmid):
    import inspect
    from com1 import exchange
    need(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]*',ssh) and
         100<=vmid<=999999999,'SSH destination and VMID')
    transport='import socket, sys, time\nfrom pathlib import Path\n'+inspect.getsource(exchange)
    command=shlex.join(['python3','-c',transport+CONTROLLER,str(vmid)])
    return ['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10',ssh,command]


def run_session(ssh,vmid,lines,*,batch4=False,verify4=False,defer_head=False,profile=False,flat=False,reader=False):
    need(1<=len(lines)<=31 and sum((batch4,verify4,defer_head,flat))<=1,'request count or mode')
    return subprocess.run(remote_command(ssh,vmid),input=json.dumps([lines,batch4,verify4,defer_head,profile,False,flat,reader]),
                          text=True,stdout=subprocess.PIPE,check=True).stdout


def unpack_groups(text,expected):
    """Recover the four variable-length responses from each aggregate frame."""
    lines=iter(text.splitlines())
    results=[]
    for _ in range(expected//4):
        need(next(lines,None)=='AIOS INFER','missing group start')
        need(re.fullmatch(r'INFER_US [0-9]+',next(lines,'')),'missing timing')
        row=next(lines,'')
        need(row.startswith('AIOS IDS '),'missing batch IDs')
        ids=list(map(int,row.split()[2:]))
        for lane in range(4):
            match=re.fullmatch(rf'AIOS LANE {lane} ([0-9]+) 0',next(lines,''))
            need(match and 1<=int(match[1])<=len(ids),'invalid lane or request status')
            count=int(match[1])
            results.append(ids[:count])
            del ids[:count]
            need(re.fullmatch(r'AIOS ROWCHECK [0-9]+',next(lines,'')),'missing row check')
        need(not ids,'trailing IDs')
    need(list(lines)==['AIOS DONE'],'incomplete batch')
    return results


def valid(limit,stop,vocab):
    need(type(limit) is int and 1<=limit<=64 and
         (stop is None or (type(stop) is int and 0<=stop<vocab)),'length or EOS')


def parse_item(line,tokens,eos,vocab):
    item=json.loads(line)
    need(isinstance(item,dict) and set(item)<={'prompt','tokens','eos'} and
         isinstance(item.get('prompt'),str),'expected prompt with optional tokens and eos')
    limit=item.get('tokens',tokens)
    stop=item.get('eos',eos)
    valid(limit,stop,vocab)
    return item['prompt'],limit,stop


def requests(prompts,source,tokens,eos,vocab):
    """Normalize a positional or JSONL queue before starting the VM."""
    need(bool(prompts)!=(source is not None),'supply prompts or --requests')
    valid(tokens,eos,vocab)
    if source is None:
        rows=[(text,tokens,eos) for text in prompts]
    else:
        rows=[]
        with source.open(encoding='utf-8') as f:
            for line in f:
                need(len(rows)<31,'request count')
                rows.append(parse_item(line,tokens,eos,vocab))
    need(1<=len(rows)<=31,'request count')
    return rows


def frames(queue,tokenizer,vocab,batch4):
    need(not batch4 or len(queue)%4==0,'batch4 requires complete groups of four')
    lines=[]
    for prompt,limit,eos in queue:
        ids=tokenizer.encode(prompt,add_special_tokens=False).ids
        need(ids and len(ids)+limit-1<=512 and min(ids)>=0 and max(ids)<vocab,'prompt length or ID')
        words=[len(ids),limit,0xffffffff if eos is None else eos,*ids]
        lines.append(' '.join(map(str,words)))
    return lines


def main():
    from tokenizers import Tokenizer
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package',type=Path)
    parser.add_argument('prompts',nargs='*')
    parser.add_argument('--requests',type=Path,help='JSONL queue with prompt and optional tokens and eos per request')
    parser.add_argument('--live',action='store_true',help='Read up to 31 JSONL requests from stdin, releasing the guest after 3 idle seconds')
    parser.add_argument('--stream',action='store_true',help='Flush each complete response or batch before shutdown')
    parser.add_argument('--ssh',required=True)
    parser.add_argument('--vmid',type=int,required=True)
    parser.add_argument('--tokens',type=int,default=8)
    parser.add_argument('--eos',type=int)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--virtio-read',action='store_true',help='Use the small SeaBIOS reader and the read-only weight disk')
    mode.add_argument('--flat',action='store_true',help='Test the separate SeaBIOS disk and restore OVMF after shutdown')
    mode.add_argument('--verify4',action='store_true',help='Verify history proposals for one request at a time')
    mode.add_argument('--defer-head',action='store_true',help='Share the full vocabulary projection across speculative positions')
    mode.add_argument('--batch4',action='store_true',help='Share weights across complete groups of four prompts')
    args=parser.parse_intermixed_args()
    flat=args.flat or args.virtio_read
    need(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]*',args.ssh) and
         100<=args.vmid<=999999999,'SSH destination and VMID')
    meta=json.loads((args.package/'guest.json').read_text())
    raw=(args.package/'tokenizer.json').read_bytes()
    need(meta['files']['data.bin']=='8e6cd5257cf4b9d670cc1f08a0adcc2b2db28e33ead8c0caa6c616168f86af2f'
         and hashlib.sha256(raw).hexdigest()==meta['source']['tokenizer.json'],'Qwen3 tokenizer and weights')
    tokenizer=Tokenizer.from_str(raw.decode())
    if args.live:
        import sys
        from delivery import InputLines,live_session
        need(not (args.prompts or args.requests or args.batch4 or args.stream),
             'use --live with stdin and one request at a time')
        valid(args.tokens,args.eos,meta['vocab'])
        def prepare(raw):
            item=parse_item(raw.decode('utf-8'),args.tokens,args.eos,meta['vocab'])
            return item,frames([item],tokenizer,meta['vocab'],False)[0]
        live_session(remote_command(args.ssh,args.vmid),InputLines(sys.stdin.fileno()),
                     prepare,tokenizer,meta['vocab'],args.verify4,args.defer_head,flat,args.virtio_read)
        return
    queue=requests(args.prompts,args.requests,args.tokens,args.eos,meta['vocab'])
    lines=frames(queue,tokenizer,meta['vocab'],args.batch4)
    from delivery import checked_result,deliver
    if args.stream:
        header=[lines,args.batch4,args.verify4,args.defer_head,False,False,flat,args.virtio_read]
        deliver(remote_command(args.ssh,args.vmid),header,queue,tokenizer,meta['vocab'])
        return
    output=run_session(args.ssh,args.vmid,lines,batch4=args.batch4,
                       verify4=args.verify4,defer_head=args.defer_head,flat=flat,reader=args.virtio_read)
    if args.batch4:
        results=unpack_groups(output,len(lines))
    else:
        rows=re.findall(r'^AIOS IDS ([0-9 ]+)$',output,re.M)
        need(len(rows)==len(lines) and 'AIOS DONE' in output,'incomplete batch')
        results=[list(map(int,line.split())) for line in rows]
    if args.verify4 or args.defer_head:
        reports=re.findall(r'^AIOS VERIFY ([0-9 ]+)$',output,re.M)
        need(len(reports)==len(results),'missing verification report')
    for i,ids in enumerate(results):
        stats=list(map(int,reports[i].split())) if args.verify4 or args.defer_head else None
        result=checked_result(queue[i],ids,tokenizer,meta['vocab'],stats)
        print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
