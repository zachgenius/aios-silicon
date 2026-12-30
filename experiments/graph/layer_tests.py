"""Traversal legality, early append and retained replay corruption cases."""
from copy import deepcopy
import unittest
from layer_plan import partitions,schedule,validate
from layer_review import TRACE,audit,read


class Layers(unittest.TestCase):
    def test_barriers(self):
        # Two five-call attention groups and several candidate cut points.
        ops = [(("Attention" if i in (1,10) else "CallGraph"),i,0,0)
               for i in (0,1,6,7,8,9,10,15)]
        slots = [dict(first=-1,last=15,bytes=200),dict(first=0,last=10,bytes=64),
                 dict(first=5,last=7,bytes=128),dict(first=8,last=10,bytes=32),
                 dict(persistent=True)]
        cuts,live = partitions(ops,slots)
        self.assertEqual((cuts,live),([8],[64]))
        for mode in ("tile","layer","product"):
            jobs = schedule(ops,3,cuts,mode)
            validate(ops,3,jobs)
            self.assertEqual([t for t,i in jobs if i==10],[0,1,2])
            self.assertEqual([t for t,i in jobs if i==15],[2])
        for bad in (jobs[:-1],jobs+jobs[-1:],jobs[::-1],[(2-t,i) if i!=15 else (t,i) for t,i in jobs]):
            with self.assertRaises(ValueError):
                validate(ops,3,bad)
        # Do not split an attention instruction or accept duplicated calls.
        with self.assertRaises(ValueError):
            partitions(ops+ops[-1:],slots)

    def test_replay(self):
        rows = read(TRACE)
        self.assertEqual(len(audit(rows)),30)
        for key,i,value in (("scores",1,"bad"),("unchanged",1,"bad"),("exact",2,"1756"),
                            ("exact",3,"bad"),("order",3,"bad"),("probe",3,"bad"),
                            ("sample",4,"nan"),("sample",5,"0"),("sample",2,"3"),
                            ("peak",-1,"16"),("snapshot",2,"1")):
            with self.subTest(key=key,index=i):
                changed = deepcopy(rows)
                next(p for p in changed if p[0]==key)[i] = value
                with self.assertRaises(ValueError):
                    audit(changed)
        item = next(p for p in rows if p[0]=="sample")
        for bad in (rows+[item],[p for p in rows if p!=item]):
            with self.assertRaises(ValueError):
                audit(bad)


if __name__=="__main__":
    unittest.main()
