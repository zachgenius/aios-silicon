"""Parse responses incrementally. Only complete, validated records may be emitted."""
from contextlib import contextmanager
import json
import re
import subprocess
from hardware import need


@contextmanager
def connection(command,header,*,live=False):
    # Keep the pipe open only for the interactive protocol. On local errors,
    # send EOF and drain the bounded response so the controller can restore the VM.
    with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          text=True,encoding='ascii',start_new_session=True) as process:
        try:
            process.stdin.write(json.dumps(header)+'\n')
            process.stdin.flush()
            if not live:
                process.stdin.close()
            yield process
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            for _ in process.stdout:
                pass
        need(process.wait()==0,'remote session failed after delivery')


def checked_result(request,ids,tokenizer,vocab,verification=None):
    _,limit,eos=request
    need(1<=len(ids)<=limit and min(ids)>=0 and max(ids)<vocab and
         (len(ids)==limit or ids[-1]==eos) and eos not in ids[:-1],'generated IDs')
    result=dict(ids=ids,continuation=tokenizer.decode(ids,skip_special_tokens=False))
    if verification is not None:
        need(len(verification)==5 and min(verification)>=0,'verification fields')
        hist,matched=verification[:4],verification[4]
        count=sum(hist)
        used=sum((k+1)*n for k,n in enumerate(hist))
        extra=int(ids[-1]==eos and used==len(ids)-1 and count>0)
        need(used<len(ids) and used-count<=matched<=min(3*count,used-count+extra),'verification counts')
        result['verification']=dict(blocks=count,matched=matched,discarded_rows=4*count-used)
    return result


def record(lines,group,tokenizer,vocab,verify=False):
    """Read one guest response or one complete independent group of four."""
    def line():
        raw=next(lines,'')
        need(raw.endswith('\n') and len(raw)<4096,'truncated or oversized reply')
        return raw[:-1]
    def numbers(tag,count=None):
        row=line()
        need(row.startswith(tag+' '),tag)
        tail=row[len(tag)+1:]
        need(re.fullmatch('[0-9]+( [0-9]+)*',tail),'invalid '+tag)
        values=list(map(int,tail.split()))
        need(count is None or len(values)==count,tag+' count')
        return values
    need(len(group) in (1,4) and not (len(group)==4 and verify),'group')
    need(line()=='AIOS INFER','missing inference')
    numbers('INFER_US',1)
    ids=numbers('AIOS IDS')
    results=[]
    for i,request in enumerate(group):
        n=len(ids)
        if len(group)==4:
            lane,n,status=numbers('AIOS LANE',3)
            need(lane==i and status==0 and 1<=n<=len(ids),'batch lane')
        need(numbers('AIOS ROWCHECK',1)[0]<2**32,'row checksum')
        stats=numbers('AIOS VERIFY',5) if verify else None
        results.append(checked_result(request,ids[:n],tokenizer,vocab,stats))
        del ids[:n]
    need(not ids,'unassigned IDs')
    return results


def finish(lines):
    need(next(lines,'')=='AIOS DONE\n' and next(lines,None) is None,'incomplete session')


def emit(result):
    print(json.dumps(result,ensure_ascii=False),flush=True)


def deliver(command,header,queue,tokenizer,vocab):
    _,batch4,verify4,defer_head,_=header[:5]
    width=4 if batch4 else 1
    with connection(command,header) as process:
        for i in range(0,len(queue),width):
            for result in record(process.stdout,queue[i:i+width],tokenizer,vocab,verify4 or defer_head):
                emit(result)
        finish(process.stdout)


class InputLines:
    """Read a pipe without hiding already-available lines in a text buffer."""
    def __init__(self,fd):
        self.fd=fd
        self.pending=bytearray()

    def has_more(self):
        import os,select
        return bool(self.pending or (select.select([self.fd],[],[],0)[0] and os.read(self.fd,1)))

    def read(self,timeout=None):
        import os,select,time
        deadline=None if timeout is None else time.monotonic()+timeout
        while b'\n' not in self.pending:
            need(len(self.pending)<=65536,'live request over 64 KiB')
            if deadline is not None:
                left=deadline-time.monotonic()
                if left<=0 or not select.select([self.fd],[],[],left)[0]:
                    return None
            data=os.read(self.fd,8192)
            if not data:
                if not self.pending:
                    return b''
                self.pending.extend(b'\n')
            else:
                self.pending.extend(data)
        i=self.pending.index(10)
        need(i<=65536,'live request over 64 KiB')
        line=bytes(self.pending[:i+1])
        del self.pending[:i+1]
        return line


def live_session(command,source,prepare,tokenizer,vocab,verify4,defer_head,flat=False,reader=False):
    """At most 31 requests in the client. Release the guest after a short idle."""
    count=0
    while count<31:
        raw=source.read()
        if not raw:
            return
        request,frame=prepare(raw)
        header=[[frame],False,verify4,defer_head,False,True,flat,reader]
        with connection(command,header,live=True) as process:
            while True:
                result,=record(process.stdout,[request],tokenizer,vocab,verify4 or defer_head)
                emit(result)
                count+=1
                raw=source.read(3) if count<31 else b''
                if not raw:
                    process.stdin.close()
                    finish(process.stdout)
                    break
                request,frame=prepare(raw)
                process.stdin.write(frame+'\n')
                process.stdin.flush()
        if count==31:
            need(not source.has_more(),'live session exceeds 31 requests')
            return
        if raw==b'':
            return
