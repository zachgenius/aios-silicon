"""Unit checks for order balance, timestamp coverage and noise rejection."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_stats import order,report


def fixture():
    rows=[]
    for r in range(-1,6):
        for j,(n,k) in enumerate(((6,59),(6,59),(32,33),(32,33))):
            if r<0 and j:continue
            v={}
            for tag in order(r+j):
                if tag=="llama":
                    v[tag]=[92.,91.,11.]
                elif tag in ("sample","old"):
                    v[tag]=[102.,101.,100.,9.,0.25,90.,0.75]
                else:
                    v[tag]=[102.,101.,100.]
            rows.append([r,"input"+str(j%2),n,k,v])
    return rows


class Review(unittest.TestCase):
    def review(self,rows):
        with redirect_stdout(StringIO()):
            return report(rows,False)

    def test_gate(self):
        rows=fixture()
        self.assertEqual(self.review(rows),[True,True])
        # Four out of twelve exceed the screen even though the signed median is zero.
        for row in [r for r in rows[1:] if r[2]==6][:4]:
            row[-1]["split"][2]=105.
        self.assertEqual(self.review(rows),[False,True])

    def test_small_gap(self):
        rows=fixture()
        for row in rows:
            row[-1]["base"][0]=92.2
            row[-1]["split"][2]=100.5
        self.assertEqual(self.review(rows),[False,False])

    def test_null(self):
        rows=fixture()
        for row in rows:
            row[-1]["old"][3]=14.
            row[-1]["old"][5]=85.
        self.assertEqual(self.review(rows),[False,False])

    def test_warmup_excluded(self):
        rows=fixture()
        rows[0][-1]["base"][0]=1e6
        self.assertEqual(self.review(rows),[True,True])

    def test_corrupt(self):
        for bad in (float("nan"),-1.,75.):
            rows=fixture()
            rows[1][-1]["sample"][5]=bad
            with self.assertRaises(ValueError):
                self.review(rows)

    def test_schedule(self):
        rows=fixture()
        rows[1][-1]=rows[5][-1]
        with self.assertRaisesRegex(ValueError,"positions"):
            self.review(rows)
        rows=fixture()
        for r in rows[1:]:
            i=r[0]
            original=order(0)
            r[-1]={k:r[-1][k] for k in original[i:]+original[:i]}
        with self.assertRaisesRegex(ValueError,"adjacent"):
            self.review(rows)


if __name__=="__main__":
    unittest.main()
