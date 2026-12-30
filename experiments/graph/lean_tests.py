"""E401 compiler safeguards and matched comparison checks."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lean_plan import plan,reuse_counter,reuse_column
from lean_review import schedule,review


class Lifetime(unittest.TestCase):
    def test_reuse(self):
        a,b=(0,256),(256,512)
        self.assertEqual(plan([([a],[]),([a],[a]),([b],[b])],768),
                         ({1:a,2:b},512))

    def test_column(self):
        loop="for(uint j=lane;j<128;j+=32)"
        source=("uint cell=i/32,lane=i%32,head=cell/128,col=cell%128;"+
                loop+"state[j/32]=p5[(head*128+j)*128+col];"+
                loop+"\n  p7[(head*128+j)*128+col]=state[j/32];")
        def direct(s):
            return reuse_column(s,(1,16,128,128),65536,5,7)
        self.assertEqual(direct(source).count("p7["),2)
        for wrong in [source.replace("128+j","128+j+1",1),source+"p5[1];",source.replace("i/32","i/16")]:
            with self.assertRaises(ValueError):direct(wrong)

    def test_counter(self):
        expr="o[i]=long((unsigned long)a[i]+1u);"
        self.assertIn("long)o[i]",reuse_counter(expr,1))
        with self.assertRaises(ValueError):reuse_counter(expr,2)
        with self.assertRaises(ValueError):reuse_counter(expr+"a[i];",1)

    def test_reject(self):
        a,b=(0,256),(256,256)
        for events in [
            [([a],[a]),([a,b],[b])], # stale read
            [([a],[a]),([b],[a,b])], # duplicate producer
            [([a,b],[a,b])],         # two simultaneous copies
            [([a],[a]),([b],[])],    # missing write
            [([(0,512)],[a])],       # size mismatch
            [([a],[a]),([(128,256)],[(128,256)])],
            [([(0,512)],[(0,512)]),([b],[b])],
        ]:
            with self.assertRaises(ValueError):plan(events,512)


class Timing(unittest.TestCase):
    def test_balanced_orders(self):
        for reverse in (0,1):
            rows=[item for r in range(4) for item in schedule(r,reverse)]
            self.assertEqual(len(rows),168)
            for g in range(4):
                warm=[x for x in rows if x[1]==g and x[2]=="warm"]
                self.assertEqual(len(warm),32)
                for i in {x[3] for x in warm}:
                    self.assertEqual(sum(x[3]==i and x[4]=="lean" for x in warm[::2]),4)

    def test_review(self):
        rows=[item+[[2 if item[4]=="depth" else 1]*3] for r in range(4) for item in schedule(r,0)]
        with redirect_stdout(StringIO()) as out:review(rows,0)
        self.assertEqual(out.getvalue().count("delta_pct -50.0 lean_wins 16"),12)
        with self.assertRaises(ValueError):review(rows[1:],0)
        with self.assertRaises(ValueError):review(rows,1)
        rows[0][-1][0]=float("nan")
        with self.assertRaises(ValueError):review(rows,0)


if __name__=="__main__":
    unittest.main()
