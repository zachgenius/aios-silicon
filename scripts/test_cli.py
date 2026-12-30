"""Offline v0.2 regression. No checkpoint download or source framework."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np
from runtime_rebuild import (ROOT, BM, CAPACITY, VOCAB, LIMIT, PROMPT, generate,
                             reference, arena_layout, digest, require, verify)


def call(*argv, reject=None, site=False):
    cmd = [sys.executable, "-B"] + ([] if site else ["-S"]) + [ROOT/"aios", *map(str,argv)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    require((p.returncode == 0 if reject is None else p.returncode != 0 and reject in p.stderr),
            (cmd, p.stdout[-300:], p.stderr[-800:]))
    return p.stdout


def package(pkg, *, parallel=False):
    values = generate(pkg, parallel=parallel)
    fields = arena_layout(pkg/"data.bin", *values)
    (pkg/"layout.h").write_text("".join(f"constexpr size_t {k}={v};\n" for k,v in fields.items()))
    # The numeric ABI bypasses the tokenizer.
    (pkg/"tokenizer.json").write_text("{}")
    hashes = {k:digest(pkg/k) for k in ("layout.h","tokenizer.json","data.bin")}
    guest = dict(parallel_rows=parallel, version=2, vocab=VOCAB, capacity=CAPACITY, link_args=values,
                 files=hashes, program=digest(pkg/"program.inc"), source={})
    (pkg/"guest.json").write_text(json.dumps(guest))
    index = dict(version=1, kind="portable", isa="unlinked", profile=None,
                 files={f.name:digest(f) for f in pkg.iterdir()})
    (pkg/"aios.json").write_text(json.dumps(index))


def decoder(tmp, qemu):
    pkg = tmp/"portable.aios"
    package(pkg)
    call("inspect", pkg)
    out = tmp/"native.aios"
    mac = platform.system() == "Darwin"
    target = "m3-max" if mac else "linux"
    args = ["compile", pkg, "--target", target, "-o", out]
    call(*args, "--capacity", 42, reject="capacity is fixed")
    call(*args, "--private-map", reject="requires --bootable")
    require(not out.exists(), "partial output")
    call(*args)
    call(*args, reject="already exists")
    ids = ",".join(map(str,PROMPT))
    gold = reference(PROMPT, LIMIT)[0]
    run = ["run", out, "--ids", ids]
    require(json.loads(call(*run, "--tokens", LIMIT)) == gold, "CLI IDs")
    require(json.loads(call(*run, "--eos", gold[0])) == gold[:1], "CLI EOS")
    call(*run, "--tokens", 65, reject="generation length")
    call(*run, "--tokens", CAPACITY, reject="generation length")
    call("run", out, "--ids", VOCAB, reject="token ID")
    verify([out/"launch",out/"guest.bin",out/"data.bin"] if mac else [out/"native/host",out/"data.bin"])
    if qemu:
        boot = tmp/"boot.aios"
        call("compile", pkg, "-o", boot, "--target", "q35", "--bootable", "--ids", ids, "--tokens", LIMIT)
        call("inspect", boot)
        subprocess.run([sys.executable,"-B",BM/"boot_test.py",boot/"vm",boot,boot/"request.bin"], check=True)
    (pkg/"program.inc").write_text("changed")
    call("compile", pkg, "--target", target, "-o", tmp/"bad", reject="missing or changed program.inc")
    (out/"data.bin").write_bytes(b"changed")
    call(*run, reject="missing or changed data.bin")
    print("PASS link and execute without site packages, bounds, integrity and EOS")


def gemm(tmp):
    from onnx import helper as h, numpy_helper, save, TensorProto
    x = np.arange(6,dtype=np.float32).reshape(3,2)
    w = np.arange(12,dtype=np.float32).reshape(4,3)
    b = np.arange(4,dtype=np.float32)
    node = h.make_node("Gemm", ["x","w","b"], ["y"], transA=1, transB=1, alpha=0.5, beta=-2.)
    graph = h.make_graph([node],"gemm",
                         [h.make_tensor_value_info("x",TensorProto.FLOAT,x.shape)],
                         [h.make_tensor_value_info("y",TensorProto.FLOAT,[2,4])],
                         [numpy_helper.from_array(w,"w"),numpy_helper.from_array(b,"b")])
    src, sample, pkg = tmp/"gemm.onnx", tmp/"sample.npz", tmp/"gemm.aios"
    save(h.make_model(graph,opset_imports=[h.make_opsetid("",18)]),src)
    np.savez(sample,x=x)
    call("compile",src,"--sample",sample,"--target","m3-max","-o",pkg,site=True)
    require(not (pkg/"sample.bin").exists(), "embedded sample")
    for backend in ("cpu","gpu"):
        out = tmp/(backend+".npz")
        call("run",pkg,"--inputs",sample,"--backend",backend,"-o",out,site=True)
        with np.load(out) as result:
            np.testing.assert_array_equal(result["y"],0.5*(x.T@w.T)-2*b)
    np.savez(sample,x=x.T)
    call("run",pkg,"--inputs",sample,"-o",tmp/"bad.npz",site=True,reject="input shape")
    print("PASS ONNX Gemm, ARM CPU and Metal, wrong shape refused")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--qemu", action="store_true")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        decoder(Path(directory), args.qemu)
        if platform.system() == "Darwin":
            gemm(Path(directory))
