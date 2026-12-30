"""Guard placement failures with small graphs independent of the checkpoint."""
import unittest

from ir import Graph
from tile_storage import compact_layout


class StorageTests(unittest.TestCase):
    def test_feedback(self):
        g = Graph()
        x = g.input("state",(2,),"float32")
        y = g.point("add",x,x)
        g.point("mul",x,x)
        width,stride = 4,1024
        state = {x.slot:0,y.slot:stride}
        writes = [(0,t) for t in range(width)]
        mapped,_ = compact_layout(g,writes,state,stride,width)
        self.assertEqual(mapped[4*stride],0)
        mapped,code = compact_layout(g,writes+[(1,None)],state,stride,width)
        self.assertGreaterEqual(mapped[4*stride],stride)
        self.assertIn("s[0+q]",code)
        for bad in (writes[1:],writes[::-1],writes[:3],writes+writes):
            with self.assertRaises(ValueError):
                compact_layout(g,bad,state,stride,width)
        with self.assertRaisesRegex(ValueError,"scratch exceeds"):
            compact_layout(g,writes,{x.slot:0,y.slot:256},256,width)

    def test_concurrent_fields(self):
        g = Graph()
        a,b = (g.input(k,(64,),"float32") for k in ("a","b"))
        y,z = g.point("add",a,a),g.point("mul",b,b)
        g.point("add",y,z)
        state = {a.slot:0,b.slot:256,y.slot:2048,z.slot:2304}
        calls = [(op,t) for op in (0,1) for t in range(4)]
        shared,_ = compact_layout(g,calls,state,2048,4)
        self.assertEqual(shared[2048],shared[2304])
        separate,_ = compact_layout(g,calls+[(2,None)],state,2048,4)
        self.assertNotEqual(separate[2048],separate[2304])


if __name__=="__main__":
    unittest.main()
