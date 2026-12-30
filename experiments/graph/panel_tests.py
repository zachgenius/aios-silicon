"""E408 offline layout, schedule and audit checks."""
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from panel_link import pack
from panel_probe import variant
from panel_review import audit
from panel_order import ENGINES,depths,groups,schedule
from step_gap_order import schedule as gap,SHAPES
from step_gap_review import audit as audit_gap,compare


class PanelTests(unittest.TestCase):
    def test_layout(self):
        for k in (1024,2048,3584):
            w=np.arange(32*k,dtype=np.uint16).reshape(32,k)
            p=pack(w)
            self.assertTrue(p.flags.c_contiguous)
            self.assertEqual(p.nbytes,w.nbytes)
            for i in range(32):
                np.testing.assert_array_equal(w[i],p[i//8,:,i%8])
        for a in (w[:17],w[:,1:],w.astype(np.float32)):
            with self.assertRaises(ValueError):
                pack(a)

    def test_kernel(self):
        for k in (1024,2048,3584):
            for r in (16,512,1024,2048,3584,4096,6144):
                src,n=variant(r,k,46000896,"panel")
                self.assertEqual(n,r*16)
                self.assertIn("weight,w+col*inner+j*8,8",src)
                self.assertNotIn("ulong2(0),true",src)
                self.assertEqual(variant(r,k,46000896,"duo")[1],n//2)

    def test_gap_balance(self):
        for rev in (0,1):
            rows=list(gap(rev))
            for i in (0,1):
                for n,k in SHAPES:
                    self.assertLessEqual(n+8*k,64)
                    orders=[[m for j,s,u,v,m in rows if (i,r,n,k)==(j,s,u,v)] for r in range(4)]
                    self.assertEqual(sum(x[0]=="backend" for x in orders),2)
            t=audit_gap([[*row,[12+row[3]*2,11+row[3]*2,10+row[3]]] for row in rows],rev)
            self.assertEqual(compare(t,8,1,7),[2,2,0,0,1,1])
            with self.assertRaises(ValueError):
                compare(t,32,1,7)

    def test_rotations(self):
        for g in groups(0):
            n,ks=depths(g)
            self.assertLessEqual(4*n*len(ks),64)
            for j in range(n):
                orders=[]
                for rev in (0,1):
                    for r in range(3):
                        row=[(k,m) for a,b,k,m in schedule(g,rev) if (a,b)==(r,j)]
                        self.assertCountEqual(row,[(k,m) for m in ENGINES for k in ks])
                        orders.append(tuple(m for k,m in row if k==ks[0]))
                self.assertEqual(len(set(orders)),6)

    def test_reject_bad_records(self):
        rows=[[g,*s,[4,3,2]] for g in groups(0) for s in schedule(g,0)]
        self.assertEqual(len(audit(rows,0)),180)
        for bad in (rows[:-1],rows[::-1],[rows[1]]+rows[1:]):
            with self.assertRaises(ValueError):
                audit(bad,0)
        rows[1][-1][-1]=float("nan")
        with self.assertRaises(ValueError):
            audit(rows,0)

    def test_reject_width(self):
        p=subprocess.run([sys.executable,"-B",Path(__file__).with_name("branch_text.py"),
                          "test","--packed-panels","--branches","4"],capture_output=True,timeout=30)
        self.assertEqual(p.returncode,2)
        self.assertIn(b"requires --branches 8",p.stderr)


if __name__=="__main__":
    unittest.main()
