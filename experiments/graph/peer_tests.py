"""E403 offline safeguards for balanced order and paired subtraction."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_review import accounting,audit,report,summary
from peer_schedule import SINGLE,GROUP,schedule


class PeerTests(unittest.TestCase):
    def test_single(self):
        rows=list(schedule("single"))
        self.assertEqual(len(rows),288)
        for i in range(18):
            orders=[[m for a,j,m in rows if (a,j)==(r,i)] for r in range(4)]
            for slot in zip(*orders):
                self.assertCountEqual(slot,SINGLE)
            self.assertCountEqual([(a,b) for row in orders for a,b in zip(row,row[1:])],
                                  permutations(SINGLE,2))

    def test_group(self):
        rows=list(schedule("group"))
        self.assertEqual(len(rows),144)
        for i in range(8):
            self.assertCountEqual([tuple(m for a,j,m in rows if (a,j)==(r,i)) for r in range(6)],
                                  permutations(GROUP))

    def test_depth(self):
        rows=list(schedule("depth"))
        self.assertEqual(len(rows),216)
        for left,right in zip(rows[::2],rows[1::2]):
            r,i,m=left
            self.assertEqual(right,(r,(i+8)%16,m))
        for j in (0,1,2,4,5,6):
            for m in GROUP:
                self.assertEqual(sum(1 for _,i,k in rows[::2] if (i,k)==(j,m)),3)

    def test_audit(self):
        rows=[[r,i,m,[8,7,6]] for r,i,m in schedule("group")]
        self.assertEqual(len(audit("group",rows)),144)
        for bad in (rows[1:],rows[::-1],rows+rows[:1]):
            with self.assertRaises(ValueError):
                audit("group",bad)
        for t in ([1,2,1],[1,1,0],[1,1,float("nan")],[1,1]):
            rows[0][-1]=t
            with self.assertRaises(ValueError):
                audit("group",rows)

    def test_counts(self):
        text="jobs=26 submissions=26 waits=26 branches=104 backup=0\n"
        text+=text.replace("104","208")
        accounting("group",text)
        for bad in (text.replace("208","104"),text.replace("waits=26","waits=25"),text+text):
            with self.assertRaises(ValueError):
                accounting("group",bad)

    def test_delta(self):
        times={(r,i,m):[4 if i>=8 else 10]*3 for r,i,m in schedule("depth")}
        out=StringIO()
        with redirect_stdout(out):
            report("depth",times,[])
        self.assertIn("32/8/4 per-extra-level n 12 ms 2.0 2.0 2.0",out.getvalue())
        with self.assertRaises(ValueError):
            summary("invalid",[(1,-1,1)])

    def test_paired(self):
        out=StringIO()
        with redirect_stdout(out):
            summary("paired",[(1,2),(10,2),(50,100)])
        self.assertIn("AIOS/peer 0.5 AIOS wins 2",out.getvalue())


if __name__=="__main__":
    unittest.main()
