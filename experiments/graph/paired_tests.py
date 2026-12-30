"""Exercise the projection pairing rule on synthetic IR, without checkpoint data."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from ir import Value
from sequence_ir import Region
from sequence_metal import paired_rows


class Projection(unittest.TestCase):
    def setUp(self):
        x=Value(0,(1,128),"float32")
        self.ops=[]
        self.g=SimpleNamespace(calls=[],constants={1,2},attrs={})
        for j,m in enumerate((256,128)):
            w=Value(1+j,(m,128),"float32")
            y=Value(3+j,(1,m),"float32")
            self.g.calls.append(("linear",(x,w),y,""))
            self.g.attrs[y.slot]={"matrix":True}
            self.ops.append(Region("rows",(j,),None,None,(x,w),(y,)))
        self.slots=[{"storage":"bf16"} for _ in range(5)]
        self.off=[0,65536,131072,196608,262144]

    def pair(self):
        return paired_rows(self.g,*self.ops,8,self.slots,8,lambda x:self.off[x.slot])

    def test_two_sizes(self):
        src,n,args=self.pair()
        self.assertEqual(n,(256+128)//8*32)
        self.assertEqual(args,self.off[:3]+[None]+self.off[3:])
        self.assertIn("gid-1024u",src)
        self.assertEqual(src.count("simdgroup_store"),2)

    def test_alias(self):
        for i in range(4):
            self.off[4]=self.off[i]+256
            self.assertIsNone(self.pair())

    def test_unshared(self):
        r=self.ops[1]
        self.ops[1]=replace(r,inputs=(replace(r.inputs[0],slot=10),r.inputs[1]))
        self.assertIsNone(self.pair())

    def test_fallback(self):
        self.slots[1]["storage"]="float32"
        self.assertIsNone(self.pair())
        self.slots[1]["storage"]="bf16"
        self.g.attrs.clear()
        self.assertIsNone(self.pair())

    def test_no_crossing_effects(self):
        self.ops[1]=replace(self.ops[1],kind="last")
        self.assertIsNone(self.pair())


if __name__=="__main__":
    unittest.main()
