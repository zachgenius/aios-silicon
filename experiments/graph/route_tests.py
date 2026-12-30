"""Small operator checks independent of checkpoint or model geometry."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch
from capture import capture
from compiler import pack
from emit import build
from ir import Graph
from routing import lower_tensor,lower_tuple,topk


class Circuit(torch.nn.Module):
    def forward(self,x,w,state,scores,bank,ids):
        values,idx = torch.topk(scores,2)
        chosen = bank[idx.flatten()]
        projected = torch.bmm(chosen,x.repeat_interleave(2,0))
        left,right = torch.split(x,[1,2],1)
        state = state.clone()
        state.copy_(torch.cat([state[:,:,1:],x],2))
        conv = torch.nn.functional.conv1d(state,w,groups=3)
        mixed = torch.select_scatter(torch.zeros_like(state),conv.squeeze(-1),2,1)
        return (values,idx,projected,bank[ids],state,conv,mixed,left,right,
                projected.sum(1),torch.nn.functional.softplus(scores))


def example():
    gen = torch.Generator().manual_seed(326)
    def normal(*shape):
        return torch.randn(*shape,generator=gen)
    return dict(x=normal(2,3,1),w=normal(3,1,4),state=normal(2,3,4),
                scores=torch.tensor([[-40.,-10.,-2.,-1.,0.],[1.,3.,4.,20.,30.]]),
                bank=normal(5,4,3),ids=torch.tensor([-1,-5,0]))


class Operators(unittest.TestCase):
    @torch.no_grad()
    def test_dynamic(self):
        m = Circuit()
        data = example()
        graph = capture(m,data)
        with tempfile.TemporaryDirectory(dir="build/capture") as d:
            root = Path(d)/"image"
            build(graph,root)
            def run(mode,inputs):
                wire = pack(graph,{k:v.numpy() for k,v in inputs.items()})
                return subprocess.run([root/"run",mode],input=wire,capture_output=True,timeout=90)
            for mode in ("cpu","gpu"):
                for inputs in (data,dict(data,scores=-data["scores"],ids=torch.tensor([1,4,2]))):
                    p = run(mode,inputs)
                    self.assertEqual(p.returncode,0,p.stderr.decode()[-1200:])
                    offset = 0
                    for gold in m(**inputs):
                        a = gold.numpy()
                        b = np.frombuffer(p.stdout,a.dtype,a.size,offset).reshape(a.shape)
                        if a.dtype.kind=="f":
                            np.testing.assert_allclose(a,b,atol=2e-6,rtol=3e-6)
                        else:
                            np.testing.assert_array_equal(a,b)
                        offset += a.nbytes
                    self.assertEqual(offset,len(p.stdout))
                for bad in (dict(ids=torch.tensor([0,1,5])),dict(ids=torch.tensor([-6,0,1])),
                            dict(scores=torch.tensor([[1.,1.,0.,0.,0.],[0.,2.,1.,1.,1.]])),
                            dict(scores=torch.tensor([[3.,1.,1.,0.,0.],[5.,4.,3.,2.,1.]])),
                            dict(scores=torch.full((2,5),float("nan")))):
                    p = run(mode,dict(data,**bad))
                    self.assertNotEqual(p.returncode,0)
                    self.assertFalse(p.stdout)
                    self.assertIn(b"index outside tensor",p.stderr)
                print("PASS",mode,"unrelated shapes, both selections, negative indexing, ties and bounds")

    def test_private(self):
        from indexed import lower
        from unroll import unroll
        g = Graph()
        bank = g.input("matrices",(4,3,3),"float32")
        ids = g.input("selectors",(2,),"int64")
        x = g.input("operand",(2,3,2),"float32")
        chosen = lower_tensor(g,"index",(bank,[ids]),{},(2,3,3),"float32")
        g.outputs["answer"] = g.matmul(chosen,x)
        direct = lower(g)
        self.assertEqual([op for op,*_ in direct.calls],["selected_matmul"])
        program = unroll(direct,2,{"operand":"answer"})
        self.assertEqual(len(program.inputs),5)
        self.assertEqual(len(program.outputs),2)
        g.outputs["exposed"] = chosen
        self.assertEqual([op for op,*_ in lower(g).calls],["index_rows","matmul"])
        del g.outputs["exposed"]
        g.outputs["second"] = g.matmul(chosen,x)
        self.assertIn("index_rows",[op for op,*_ in lower(g).calls])
        for n,links in ((0,{"operand":"answer"}),(65,{"operand":"answer"}),
                        (3,{"selectors":"answer"}),(2,{"bad":"answer"}),(2,{})):
            with self.assertRaises(ValueError):
                unroll(direct,n,links)
        with tempfile.TemporaryDirectory(dir="build/capture") as d:
            root = Path(d)/"image"
            build(program,root)
            rng = np.random.default_rng(328)
            a,b = rng.normal(size=(2,4,3,3)).astype("<f4")
            x = rng.normal(size=(2,3,2)).astype("<f4")
            j,k = np.array([-1,0],"<i8"),np.array([1,-4],"<i8")
            inputs = {"0/matrices":a,"0/selectors":j,"0/operand":x,"1/matrices":b,"1/selectors":k}
            first = a[j]@x
            gold = np.stack([first,b[k]@first])
            for mode in ("cpu","gpu"):
                def run():
                    return subprocess.run([root/"run",mode],input=pack(program,inputs),
                                          capture_output=True,timeout=60)
                p = run()
                self.assertEqual(p.returncode,0,p.stderr)
                np.testing.assert_allclose(np.frombuffer(p.stdout,"<f4").reshape(gold.shape),
                                           gold,rtol=2e-6,atol=2e-6)
                for id in (4,-5):
                    inputs["1/selectors"] = np.array([id,0],"<i8")
                    p = run()
                    self.assertNotEqual(p.returncode,0)
                    self.assertFalse(p.stdout)
                inputs["1/selectors"] = k
                print("PASS",mode,"selected products, two-step feedback, public and shared gather fallback")

    def test_reject(self):
        g = Graph()
        x = g.input("x",(1,3,5),"float32")
        w = g.input("w",(3,1,2),"float32")
        for args in ((6,),(1,0),(2,-1,False),(0,),(2,-1,True,False)):
            with self.assertRaises(ValueError):
                topk(g,x,*args)
        with self.assertRaises(ValueError):
            lower_tuple(g,"split_with_sizes",(x,[2,2],2),{})
        for op,args in (("conv1d",(x,w,None,[1],[0],[1],1)),("index",(x,[w])),
                        ("sum",(x,[4])),("copy",(x,w)),("select_scatter",(x,w,1,4)),
                        ("softplus",(x,2)),("repeat_interleave",(x,0,0))):
            with self.assertRaises(ValueError):
                lower_tensor(g,op,args,{},x.shape,x.dtype)


if __name__=="__main__":
    unittest.main()
