"""E409 offline address arithmetic, archive and paired-record checks."""
from pathlib import Path
import json
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_metal import matrix,vector
from one_block import BLOCKS,narrow,wide
from one_order import MODES,SHAPES,schedule,widths
from one_review import audit,paired
from one_start import artifact,ONE,ROOT
from one_check import STAMP,pins


class LayoutTests(unittest.TestCase):
    def test_matrix(self):
        for m,k in ((6144,1024),(1024,2048),(1024,3584)):
            for tile in (8,16):
                src=matrix(m,k,tile)
                self.assertIn(f"src+(col+8*c)*{k}u+j*8,8",src)
                self.assertNotIn("ulong2(0),true",src)
                self.assertNotIn("b.p",src)
        with self.assertRaises(ValueError):
            matrix(17,128,16)

    def test_offset(self):
        # Invert the vector reader's ushort4 address independently.
        for k in (1024,2048,3584):
            seen=set()
            for q in (0,4,8,12):
                for j in range(k//4):
                    for t in range(4):
                        off=q//8*8*k+q%8+4*(j*8+t*2)
                        self.assertEqual((off//(8*k)*8+off%8,off//8%k),(q,j*4+t))
                        seen.add(off)
            self.assertEqual(len(seen),4*k)

    def test_mask(self):
        for width in (1,2,4):
            self.assertNotIn("done[",vector(16,1024,width))
        self.assertIn("done[r]",vector(16,1024,4,46000896))
        with self.assertRaises(ValueError):
            vector(16,1024,2,46000896)

    def test_blocks(self):
        for b in BLOCKS:
            self.assertIn(f"block={b//4}",narrow(16,1024,4,b))
            self.assertIn(f"j%{b},{b},ulong2(0),true",wide(16,1024,46000896,b))
        with self.assertRaises(ValueError):
            wide(16,1024,46000896,7)

    def test_pairs(self):
        for rev in (0,1):
            rows=[]
            for b in widths(rev):
                calls=list(schedule(b,rev))
                self.assertLessEqual(10*len(SHAPES[b]),64)
                for n,k in SHAPES[b]:
                    self.assertLessEqual(n+b*k,64)
                    for j in (0,1):
                        slots=[m for r,x,u,v,m in calls if (x,u,v)==(j,n,k)]
                        self.assertCountEqual(slots[::2],MODES*2)
                        self.assertCountEqual(slots[1::2],MODES*2)
                rows.extend([b,*s,[3,2,1]] for s in calls)
            self.assertEqual(len(audit(rows,rev)),160)
            for bad in (rows[:-1],rows[::-1],[rows[1]]+rows[1:]):
                with self.assertRaises(ValueError):
                    audit(bad,rev)
        self.assertEqual(paired([1,7,9],[4,8,1])[:3],[7,4,-1])

    def test_files(self):
        self.assertEqual(pins(),json.loads(STAMP.read_text())["files"])
        self.assertEqual(list(ONE.glob("*.bin")),[ONE/"data.bin"])
        a,b=artifact(True),artifact(False)
        self.assertEqual(a[0],(ROOT/"data.bin").stat().st_size)
        self.assertEqual(b[0]-a[0],(ROOT/"panel.bin").stat().st_size)
        self.assertLess(a[1],b[1])
        print("runtime bytes and file counts",a,b)


if __name__=="__main__":
    unittest.main()
