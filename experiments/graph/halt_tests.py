"""E402 range counts, group exit and paired schedule safeguards."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
from halt_review import MODES,ORDERS,BLOCKS,work,schedule,replay
from halt_panel import OFF,common


class StopTests(unittest.TestCase):
    def test_common(self):
        rows=[(1,0,[2,3,5,6]),(2,0,[2,5,3,7])]
        self.assertEqual(common(rows,4),(3,3))
        self.assertEqual(common([(a,b,t[:2]) for a,b,t in rows],2),(2,OFF))

    def test_work(self):
        self.assertEqual(work(12,[1]*4),(48,4,4,649))
        self.assertEqual(work(12,[4,2,2,5]),(48,20,13,649+4*679))
        self.assertEqual(work(4,[1,4,4,4,4,4,4,2]),(32,32,27,653+3*683))
        for k,ns in ((4,[1]*3),(16,[1]*4),(4,[0]*4),(4,[5]*4)):
            with self.assertRaises(ValueError):work(k,ns)

    def test_orders(self):
        for rev in (0,1):
            for block in BLOCKS:
                rows=list(schedule(block,rev))
                for i in block:
                    self.assertCountEqual([tuple(m for a,j,m in rows if a==r and j==i)
                                           for r in range(6)],ORDERS)

    def test_telemetry(self):
        lines=["Clean working tree","reverse 0"]
        for j,block in enumerate(BLOCKS):
            b=(4,8,4)[j]
            k=(12,6,12)[j]
            for r,i,m in schedule(block,0):
                ns=[{12:1,14:5,16:9}.get(i,k)]*b
                lines.append("sample "+json.dumps([r,i,m,k,ns,[1,1,1]]))
            for m in reversed(MODES):
                lines.append(f"{m}_generate fork jobs=37 submissions=37 waits=37 branches={37*b} backup=0")
            levels=37*k-(6*(11+7+3) if j==2 else 0)
            commands=levels*(675+b)-37*30
            lines.append(f"halt_generate halt requested={37*k*b} executed={b*levels} useful={b*levels} commands={commands}")
        lines.extend(["PASS exact timed E402 outputs","Suite exit=0"])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"record"
            path.write_text("\n".join(lines))
            with redirect_stdout(StringIO()):replay(path)
            path.write_text(path.read_text().replace("commands=","commands=9",1))
            with self.assertRaises(ValueError):replay(path)


if __name__=="__main__":
    unittest.main()
