"""Compare the compiled text interface with a separate tokenizer oracle."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import random
import shutil
import subprocess

import tokenizers

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/baremetal"))
from text_tables import compile_codec,check

ENGINE = Path(__file__).resolve().parents[1]/"experiments/baremetal"


def run(file,directory):
    directory.mkdir()
    report = compile_codec(file,directory)
    for name in ("test_byte_bpe.cpp","byte_bpe.hpp"):
        shutil.copyfile(ENGINE/name,directory/name)
    subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-shared","-fPIC",
                    "test_byte_bpe.cpp","-o","test.so"],check=True,cwd=directory)
    lib = ct.CDLL(str((directory/"test.so").resolve()))
    lookup = lib.check_text
    lookup.argtypes = [ct.c_char_p,ct.c_char_p,ct.c_uint,ct.POINTER(ct.c_uint),ct.c_uint]
    lookup.restype = ct.c_uint
    table = (directory/"codec.bin").read_bytes()
    oracle = tokenizers.Tokenizer.from_file(str(file))
    decode = lib.decode_one
    decode.argtypes = [ct.c_char_p,ct.c_uint,ct.c_char_p]
    decode.restype = ct.c_uint
    out = ct.create_string_buffer(256)
    maximum = 0
    for i in range(report["params"]["TOKENS"]):
        n = decode(table,i,out)
        check(0<n<=256 and out.raw[:n].decode(errors="replace")==oracle.decode([i],skip_special_tokens=False),
              ("decoded token",i,n))
        maximum = max(n,maximum)
    specials = [s["content"] for s in json.loads(file.read_text())["added_tokens"]]
    samples = ["we're they'll isn't I'd I'm you've","ABC 中文 🌕\t  é ١٩","test \n  .  ",
               "Hello world","Hello 123","1  2 3  4","a \t \n b","a\x00b","e\u0301",
               "a"*64,"<|im_start|>user\nHello<|im_end|>","  \r\n\r\n\t!",
               "食べ物， １２３", "नमस्ते", "ß Σ 👩‍💻", "1\u2003\u2003a"]
    samples.extend("xyz "+s+"! 3"+s for s in specials)
    rng = random.Random(820)
    alphabet = ["a"," "," ","  ","\t","\n","Ü","𐐀","3","９","Ⅷ","_","'s","'ll",
                "’","\r","🌏","\u00a0","爱","い","!!","ing","test","<|im_end|>","\u0300"]
    for _ in range(4096):
        text = "".join(rng.choices(alphabet,k=rng.randint(1,22)))
        samples.append(text.encode()[:64].decode(errors="ignore"))
    ids = (ct.c_uint*64)()
    valid = 0
    for text in samples:
        data = text.encode()
        expected = oracle.encode(text,add_special_tokens=False).ids
        n = lookup(table,data,len(data),ids,64)
        check(n==len(expected) and ids[:n]==expected,(text,expected,n,ids[:n]))
        n = lookup(table,data,len(data),ids,8)
        check(n==(len(expected) if len(expected)<=8 else 0),"capacity")
        valid += bool(n)
    bad = [b"",b"x"*65,b"\x80",b"\xc0\x80",b"\xe0\x80\x80",b"\xed\xa0\x80",
           b"\xf0\x80\x80\x80",b"\xf4\x90\x80\x80",b"\xe2\x80",b"\xc2b"]
    if not oracle.encode(chr(4),add_special_tokens=False).ids:
        bad.append(bytes([4]))
    for data in bad:
        check(not lookup(table,data,len(data),ids,8),"invalid text")
    print(json.dumps(dict(**report,seed=820,oracle=tokenizers.__version__,matches=len(samples),
                          fits=valid,refused=len(bad),decoded=i+1,max_token_bytes=maximum)))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    run(args.file,args.out)
