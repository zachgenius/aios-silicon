"""Reproduce fixed graph checks on Mac with ONNX's independent evaluator."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import helper as h, numpy_helper, TensorProto
from onnx.reference import ReferenceEvaluator
from test_cli import call


def compare(root, src, samples, oracle):
    root.mkdir()
    pkg, inputs = root/"graph.aios", root/"in.npz"
    np.savez(inputs, **samples[0])
    call("compile",src,"--sample",inputs,"--target","m3-max","-o",pkg,site=True)
    peak = {"cpu":0., "gpu":0.}
    for i, sample in enumerate(samples):
        np.savez(inputs, **sample)
        expected = oracle(sample)
        for device in peak:
            out = root/f"{device}-{i}.npz"
            call("run",pkg,"--inputs",inputs,"--backend",device,"-o",out,site=True)
            with np.load(out) as result:
                if result.files != list(expected):
                    raise ValueError("output names")
                for name, ref in expected.items():
                    got = result[name]
                    if got.dtype != ref.dtype or got.shape != ref.shape or not np.isfinite(got).all():
                        raise ValueError("output type, shape or finiteness")
                    np.testing.assert_allclose(got, ref, atol=3e-5, rtol=3e-5)
                    peak[device] = max(peak[device],float(abs(got-ref).max()))
    print("PASS", root.name, len(samples), "inputs, peak errors", peak, flush=True)


def evaluator(src):
    ref = ReferenceEvaluator(str(src))
    return lambda sample: dict(zip(ref.output_names,ref.run(None,sample),strict=True))


def synthetic(tmp):
    rng = np.random.default_rng(592)
    shape = (2,3,7)
    samples = [{"x":x} for x in (rng.normal(size=shape).astype("f"),np.ones(shape,"f"))]
    def graph(node, tensors, version):
        def info(name):
            return h.make_tensor_value_info(name,TensorProto.FLOAT,shape)
        g = h.make_graph([node],"check",[info("x")],[info("y")],
                         [numpy_helper.from_array(v,k) for k,v in tensors.items()])
        m = h.make_model(g,opset_imports=[h.make_opsetid("",version)])
        src = tmp/"fixture.onnx"
        onnx.save(m,src)
        return src
    for axis in (-1,1):
        tensors = dict(scale=rng.normal(size=shape[axis:]).astype("f"))
        if axis==1:
            tensors["bias"] = rng.normal(size=shape[axis:]).astype("f")
        node = h.make_node("LayerNormalization",["x",*tensors],["y"],axis=axis,epsilon=1e-4)
        src = graph(node,tensors,18)
        compare(tmp/f"norm{axis}",src,samples,evaluator(src))
    node = h.make_node("Softmax",["x"],["y"],axis=1)
    src = graph(node,{},11)
    def legacy(sample):
        x = sample["x"].astype(np.float64).reshape(2,-1)
        exp = np.exp(x-x.max(axis=1,keepdims=True))
        return {"y":(exp/exp.sum(axis=1,keepdims=True)).reshape(shape).astype("f")}
    compare(tmp/"legacy",src,samples,legacy)
    src = graph(node,{},18)
    compare(tmp/"modern",src,samples,evaluator(src))


def originals(tmp, models):
    rng = np.random.default_rng(595)
    images = [{"Input3":rng.normal(size=(1,1,28,28)).astype("f")} for _ in range(3)]
    src = models/"vision/mnist-12.onnx"
    compare(tmp/"mnist",src,images,evaluator(src))
    cases = []
    for length in (7,4,1):
        ids = rng.integers(1,80,size=(2,7),dtype=np.int64)
        mask = np.ones_like(ids)
        mask[1,length:] = 0
        cases.append(dict(input_ids=ids,attention_mask=mask,token_type_ids=np.zeros_like(ids)))
    src = models/"text/onnx/model.onnx"
    compare(tmp/"encoder",src,cases,evaluator(src))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--models",type=Path,help="also check local MNIST and text encoder fixtures")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        synthetic(Path(tmp))
        if args.models:
            originals(Path(tmp),args.models)
