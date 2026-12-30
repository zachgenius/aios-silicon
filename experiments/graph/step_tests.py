"""Small compiler checks for counterexamples absent from the deployed fixture."""
import unittest
import numpy as np

from ir import Graph
from step_ir import Unit,simplify,normalization,validate
from step_chain import combine


def source(g):
    slots=[dict(storage=x.dtype) for x in g.values]
    units=[Unit(op,args,(v,),j) for j,(op,args,v,_) in enumerate(g.calls)]
    validate(g,units)
    return units,slots


class TestStep(unittest.TestCase):
    def test_views(self):
        g=Graph()
        x=g.input("x",(1,2,3),"float32")
        a=g.permute(x,(1,0,2))
        b=g.permute(a,(2,1,0))
        g.outputs["out"]=g.point("neg",b)
        units,_=source(g)
        result=simplify(g,units)
        validate(g,result)
        self.assertEqual([u.kind for u in result],["transpose","neg"])
        self.assertEqual(result[0].inputs,(x.view(a.shape),))

    def test_norm(self):
        g=Graph()
        x=g.input("x",(3,64),"float32")
        eps=g.constant(np.array(1e-6,dtype="float32"))
        sq=g.point("mul",x,x)
        mean=g.reduce("mean",sq,-1)
        plus=g.point("add",mean,eps)
        g.outputs["y"]=g.point("mul",x,g.point("rsqrt",plus))
        units,slots=source(g)
        norm=normalization(g,units,slots)
        validate(g,norm)
        self.assertEqual([u.kind for u in norm],["norm"])
        g.outputs["save"]=sq
        self.assertEqual(normalization(g,units,slots),units)
        del g.outputs["save"]
        # Keep a plausible shape but replace the reduction formula.
        g.calls[1]=(*g.calls[1][:3],"o[i]=a[i];")
        self.assertEqual(normalization(g,units,slots),units)

    def test_fanout(self):
        g=Graph()
        x=g.input("x",(3,32),"float32")
        u=g.point("mul",x,x)
        v=g.point("add",u,x)
        y=g.point("silu",v)
        g.outputs.update(a=u,b=y)
        units,slots=source(g)
        result=combine(g,units,slots,{})
        self.assertEqual(len(result),1)
        self.assertEqual(result[0].inputs,(x,))
        self.assertEqual(result[0].outputs,(u,y))
        self.assertEqual(result[0].shader[1],u.count+y.count)

    def test_checked_read(self):
        g=Graph()
        x=g.input("x",(6,2),"float32")
        i=g.input("i",(1,),"int64")
        g.gather(x,i)
        g.outputs["y"]=g.point("neg",g.point("silu",x))
        units,slots=source(g)
        result=combine(g,simplify(g,units),slots,{})
        self.assertEqual([u.kind for u in result],["embedding","chain"])
        with self.assertRaisesRegex(ValueError,"error path"):
            validate(g,result[1:])


if __name__=="__main__":
    unittest.main()
