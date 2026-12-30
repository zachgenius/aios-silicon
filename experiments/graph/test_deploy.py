"""Test deployment and rejection paths independently of the source environment."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import onnx
from onnx import helper,TensorProto
from ir import check
from exchange import read

def smoke():
    source=Path("models/graphs/vision/mnist-12.onnx")
    with tempfile.TemporaryDirectory(dir="build/capture") as folder:
        path=Path(folder)
        x=np.arange(784,dtype=np.float32).reshape(1,1,28,28)/784
        np.savez(path/"example.npz",Input3=x)
        image=path/"image"
        subprocess.run([sys.executable,"-B",Path(__file__).with_name("compiler.py"),
                        source,path/"example.npz",image],check=True)
        data=(image/"sample.bin").read_bytes()
        check(x.tobytes()==data,"packing")
        deploy=path/"deploy"
        deploy.mkdir()
        for name in ("run","data.bin"):
            shutil.copy2(image/name,deploy/name)
        def launch(mode,data,reason=None):
            proc=subprocess.run([str((deploy/"run").resolve()),mode],input=data,capture_output=True,
                                cwd=deploy,env={"PATH":"/usr/bin:/bin"})
            if reason:
                check(proc.returncode==1 and not proc.stdout and reason.encode() in proc.stderr,reason)
            else:
                check(proc.returncode==0 and len(proc.stdout)==40,"standalone "+mode)
                return np.frombuffer(proc.stdout,dtype=np.float32)
        check(np.allclose(launch("cpu",data),launch("gpu",data),rtol=1e-4,atol=1e-4),"standalone output")
        launch("cpu",b"","missing input")
        launch("gpu",data[:-1],"incomplete request")
        with (deploy/"data.bin").open("r+b") as f:
            first=f.read(1)
            f.seek(0)
            f.write(bytes([first[0]^1]))
        launch("cpu",data,"weight digest mismatch")
        a,b=[helper.make_tensor_value_info(s,TensorProto.FLOAT,[2]) for s in ("a","b")]
        graph=helper.make_graph([helper.make_node("Floor",["a"],["b"])],"unhandled",[a],[b])
        onnx.save(helper.make_model(graph,opset_imports=[helper.make_opsetid("",13)]),path/"bad.onnx")
        try:
            read(path/"bad.onnx",{})
        except ValueError as e:
            check("unsupported ONNX operation Floor" in str(e),"unexpected error")
        else:
            raise AssertionError("unhandled op accepted")
        print("PASS CLI, two-file CPU and Metal deployment, empty and short requests, corrupt weights, unsupported op")


if __name__=="__main__":
    smoke()
