"""E333. Adversarial layer identities and exact integer position operations."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import torch
from cache_links import links_for
from capture import capture
from compiler import pack
from emit import build
from ir import Graph


class Position(torch.nn.Module):
    def forward(self,x,y,p):
        pos = torch.arange(5)+p
        valid = pos[:,None]<=torch.arange(7)
        mask = torch.where(valid,torch.zeros(1),torch.finfo(torch.float32).min)
        return pos,valid,mask,torch.slice_scatter(x,y,1,-7,8,3)


class HybridTests(unittest.TestCase):
    def test_order(self):
        g = Graph()
        x = g.input("hidden",(4,),"float32")
        a,b = (g.input(k,(4,),"float32") for k in ("a","b"))
        g.outputs["early"] = y = g.point("add",x,a)
        g.outputs["late"] = g.point("mul",y,b)
        paths = dict(a=(0,"memory",0),b=(1,"memory",0))
        t = dict(late="b",early="a")
        with self.assertRaises(ValueError):
            links_for(g,paths,t)
        self.assertEqual(links_for(g,paths,t,ordered=True),dict(a="early",b="late"))
        for p,q in [(paths,dict(late="a",early="b")),(dict(a=paths["b"],b=paths["a"]),t),
                    (dict(paths,b=(0,"memory",1)),t)]:
            with self.assertRaises(ValueError):
                links_for(g,p,q,ordered=True)

    def test_ops(self):
        m = Position()
        inputs = dict(x=torch.arange(48,dtype=torch.float32).reshape(2,8,3),
                      y=-torch.arange(18,dtype=torch.float32).reshape(2,3,3),p=torch.tensor(0))
        g = capture(m,inputs)
        with tempfile.TemporaryDirectory(dir="build/capture") as d:
            root = Path(d)/"image"
            build(g,root)
            for mode in ("cpu","gpu"):
                for p in (-2,0,5,2**63-2):
                    inputs["p"] = torch.tensor(p)
                    wire = pack(g,{k:v.numpy() for k,v in inputs.items()})
                    proc = subprocess.run([root/"run",mode],input=wire,capture_output=True,timeout=60)
                    self.assertEqual(proc.returncode,0,proc.stderr.decode()[-400:])
                    self.assertEqual(proc.stdout,b"".join(x.numpy().tobytes() for x in m(**inputs)))
                print("PASS",mode,"mask, integer wrap, comparison and strided slice update")


if __name__=="__main__":
    unittest.main()
