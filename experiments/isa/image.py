"""Small reader for the exact nested Mach-O objects in our M3 Max probe corpus."""
import struct
from probes import slices,check

G15S=(0x1000013,0x1a3)


def locate(blob,section,expected_pc=64):
    check(len(blob)>=32,"short object")
    magic,cpu,sub,_,count,n=struct.unpack_from("<6I",blob)
    check((magic,cpu,sub)==(0xfeedfacf,*G15S) and n<=len(blob)-32 and count<=64,"Mach-O")
    end=32+n
    pos=32
    spans=[]
    symbols=[]
    for _ in range(count):
        check(pos+8<=end,"short command")
        cmd,size=struct.unpack_from("<II",blob,pos)
        check(size>=8 and pos+size<=end,"command bounds")
        if cmd==25:
            check(size>=72,"segment bounds")
            num,=struct.unpack_from("<I",blob,pos+64)
            check(size==72+80*num,"section table")
            for i in range(num):
                name,seg,addr,length,start=struct.unpack_from("<16s16sQQI",blob,pos+72+80*i)
                if (seg.rstrip(b"\0"),name.rstrip(b"\0"))==(b"__TEXT",section):
                    check(end<=start and 0<length<=len(blob)-start,"section bounds")
                    spans.append((start,length,addr,i+1))
        if cmd==2:
            check(size==24,"symbol command")
            symbols.append(struct.unpack_from("<4I",blob,pos+8))
        pos+=size
    check(pos==end and len(spans)==1,"missing or ambiguous section")
    start,length,addr,ordinal=spans[0]
    if section==b"__compute":
        return start,length
    check(len(symbols)==1 and ordinal==1,"symbol layout")
    table,num,strings,span=symbols[0]
    check(0<num<=128 and end<=table<=len(blob)-16*num and end<=strings<=len(blob)-span,
          "symbols out of bounds")
    entries={}
    for j in range(num):
        off,kind,sect,_,pc=struct.unpack_from("<IBBHQ",blob,table+16*j)
        check(off<span and kind==15 and sect==ordinal and addr<=pc<addr+length,"symbol")
        name,sep,_=blob[strings+off:strings+span].partition(b"\0")
        check(sep and name not in entries,"symbol name")
        entries[name]=pc-addr
    check(set(entries)=={b"_agc.main",b"_agc.main.constant_program"} and
          entries[b"_agc.main.constant_program"]==0 and entries[b"_agc.main"]>0,"entry points")
    pc=entries[b"_agc.main"]
    check(pc==expected_pc and pc in (64,128,192),"unexpected constant program span")
    return start+pc,length-pc


def entry(raw,expected_pc=64):
    off,n=slices(raw)[G15S]
    compute,m=locate(raw[off:off+n],b"__compute")
    start=off+compute
    rel,size=locate(raw[start:start+m],b"__text",expected_pc)
    return start+rel,raw[start+rel:start+rel+size]
