"""Compile the bounded Digits + ByteLevel BPE contract into read-only tables."""
import argparse
from array import array
import hashlib
import json
from pathlib import Path
import sys
import unicodedata


def check(ok,why):
    if not ok:
        raise ValueError(why)


def byte_alphabet():
    keep = [*range(33,127),*range(161,173),*range(174,256)]
    codes = dict(zip(keep,keep))
    extra = 256
    for b in range(256):
        if b not in codes:
            codes[b] = extra
            extra += 1
    return [chr(codes[b]) for b in range(256)]


def classify(i):
    c = chr(i)
    cat = unicodedata.category(c)
    if cat=="Cn":
        return 0  # Fail closed when the host database cannot classify a code point.
    if cat.startswith("N"):
        return 1
    if cat.startswith("L"):
        return 2
    if c.isspace() and not 28<=i<=31:
        return 4
    return 5


def compile_codec(file,directory):
    d = json.loads(file.read_bytes())
    check(isinstance(d,dict) and isinstance(d.get("model"),dict),"missing tokenizer model")
    check(d.get("padding") is None and d.get("truncation") is None,"unsupported padding or truncation")
    m = d["model"]
    check(d["normalizer"] is None and d["post_processor"] is None and
          d["pre_tokenizer"]==dict(type="Sequence",pretokenizers=[
              dict(type="Digits",individual_digits=True),
              dict(type="ByteLevel",add_prefix_space=False,trim_offsets=True,use_regex=True)]) and
          d["decoder"]==dict(type="ByteLevel",add_prefix_space=True,trim_offsets=True,use_regex=True),
          "unsupported splitting or decoding")
    check(m["type"]=="BPE" and all(m.get(k) is None for k in
          ("dropout","unk_token","continuing_subword_prefix","end_of_word_suffix"))
          and not any(m.get(k) for k in ("byte_fallback","ignore_merges")),"unsupported BPE")
    vocab = m["vocab"]
    specials = d["added_tokens"]
    check(len(vocab)<65536 and sorted(vocab.values())==list(range(len(vocab))) and
          0<len(specials)<=32 and len(m["merges"])<65535,"table geometry")
    for i,s in enumerate(specials):
        check(s==dict(id=i,content=s["content"],single_word=False,lstrip=False,rstrip=False,
                      normalized=False,special=True) and s["content"].isascii() and
              vocab.get(s["content"])==i and 0<len(s["content"])<=64,"special token")
    alphabet = byte_alphabet()
    reverse = {c:i for i,c in enumerate(alphabet)}
    symbols = [vocab.get(c,65535) for c in alphabet]
    check(all(i>=len(specials) for i in symbols),"special token shadows byte alphabet")
    merges = {}
    for rank,entry in enumerate(m["merges"]):
        a,b = entry.split(" ") if isinstance(entry,str) else entry
        key = (vocab[a]<<16)|vocab[b]
        check(key not in merges and a and b,"duplicate or empty merge")
        merges[key] = (key<<32)|(rank<<16)|vocab[a+b]
    blob = bytearray()
    spans = []
    for name,i in sorted(vocab.items(),key=lambda kv:kv[1]):
        raw = name.encode("ascii") if i<len(specials) else bytes(reverse[c] for c in name)
        check(0<len(raw)<=256,"token length")
        spans.append((len(blob)<<8)|(len(raw)&255))  # zero encodes 256 octets
        blob.extend(raw)
    check(sys.byteorder=="little","little endian table writer")
    table = array("Q")
    def append(vals):
        start = len(table)
        table.extend(vals)
        return start
    def octets(buf):
        start = len(table)
        table.frombytes(bytes(buf)+bytes(-len(buf)%8))
        return start
    params = dict(SYMBOLS=append(symbols),RANKS=append(sorted(merges.values())),
                  SPANS=append(spans),OCTETS=octets(blob),
                  CLASSES=octets(bytearray(map(classify,range(0x110000)))),
                  PAIRS=len(merges),SPECIALS=len(specials),TOKENS=len(vocab))
    with (directory/"codec.bin").open("xb") as f:
        table.tofile(f)
    with (directory/"codec.h").open("x") as f:
        for k,v in params.items():
            print(f"constexpr unsigned {k}={v}u;",file=f)
    return dict(params=params,unmapped=symbols.count(65535),bytes=len(table)*8,unicode=unicodedata.unidata_version,
                sha256=hashlib.sha256(table).hexdigest(),source=hashlib.sha256(file.read_bytes()).hexdigest())


def attach(path,meta):
    info=compile_codec(path/"tokenizer.json",path)
    check(info["source"]==meta["files"]["tokenizer.json"],"tokenizer digest")
    check(info["params"]["TOKENS"]==meta["vocab"],"guest vocabulary")
    desc=dict(kind="byte-bpe-v1",source=info["source"],bytes=info["bytes"],
              sha256=info["sha256"],unicode=info["unicode"],input_limit=64)
    check(0<desc["bytes"]<=16<<20,"guest codec limit")
    (path/"guest-text.json").write_text(json.dumps(desc)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tokenizer",type=Path)
    cli.add_argument("directory",type=Path)
    args = cli.parse_args()
    print(json.dumps(compile_codec(args.tokenizer,args.directory)))
