"""Counterexamples for discovery and state binding. No model-specific paths."""
from types import SimpleNamespace
import unittest
import torch
from ir import Graph
from cache_links import links_for,tensors,observe
from resident_build import bindings
from unroll import unroll


class StateTests(unittest.TestCase):
    def fixture(self,ambiguous=False):
        g = Graph()
        x = g.input("hidden",(8,),"float32")
        a,b = (g.input(k,(8,),"float32") for k in ("first","second"))
        g.outputs["left"] = g.point("add",a,b if ambiguous else x)
        g.outputs["right"] = g.point("mul",b,x)
        g.outputs["last"] = g.point("sub",x,x)
        return g,{"first":(0,"rows",0),"second":(0,"rows",1)}

    def test_targets(self):
        g,paths = self.fixture()
        targets = {"right":"second","last":None,"left":"first"}
        self.assertEqual(links_for(g,paths,targets),{"first":"left","second":"right"})
        for bad in (dict(targets,left=None),dict(targets,left="second",right="first"),
                    dict(targets,left="second"),dict(targets,left="unknown"),
                    {"left":"first","right":"second"},dict(targets,last="first")):
            with self.assertRaises(ValueError):
                links_for(g,paths,bad)
        with self.assertRaises(ValueError):
            links_for(*self.fixture(True),targets)
        with self.assertRaises(ValueError):
            links_for(g,dict(paths,second=paths["first"]),targets)
        g.outputs["left"] = g.inputs["first"]
        with self.assertRaises(ValueError):
            links_for(g,paths,targets)

    def test_storage(self):
        v = torch.zeros(8)
        cache = SimpleNamespace(layers=[SimpleNamespace(state={0:v,1:v.view(2,4)})])
        with self.assertRaises(ValueError):
            tensors(cache)
        cache.layers[0].state[1] = torch.ones(8)
        def modified(x,cache,**kw):
            cache.layers[0].state[1].add_(x)
        self.assertEqual(observe(modified,2,cache),[(0,"state",1)])
        def replaced(x,cache,**kw):
            cache.layers[0].state[0] = torch.ones(8)
        with self.assertRaises(ValueError):
            observe(replaced,1,cache)
        with self.assertRaises(ValueError):
            observe(lambda x,**kw:None,1,cache)

    def test_operands(self):
        g,_ = self.fixture()
        links = {"first":"left","second":"right"}
        p = unroll(g,3,links)
        stride,mask,saved,rows = bindings(p,links,3)
        self.assertEqual(stride,512)
        self.assertEqual(mask,[0,1,1,0,0])
        self.assertEqual(saved,[512,768,-1,1024,1280,-1,1536,1792,-1])
        for i in range(3):
            self.assertEqual(rows[3*i],[i*512,-1,-1,-1,(i+1)*512])
            self.assertEqual(rows[3*i+1],[i*512+256,-1,-1,-1,(i+1)*512+256])
            self.assertEqual(rows[3*i+2],[-1]*5)
        p.outputs["1/left"] = p.outputs["0/left"]
        with self.assertRaises(ValueError):
            bindings(p,links,3)


if __name__=="__main__":
    unittest.main()
