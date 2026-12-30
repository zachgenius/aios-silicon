"""Offline checks for the E396 decision and E398 comparison."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import fork_review as branch
import twin_review as twin


class Comparisons(unittest.TestCase):
    def test_pairing(self):
        def trials(gain):
            return [[r,k,i,o,[[[10,11,10-gain][j],2,1] for j in o]]
                    for r in range(6) for k,i,o in twin.schedule(r)]
        for gain,p in ((2,True),(.2,False)):
            with redirect_stdout(StringIO()) as f:
                twin.report(trials(gain))
            self.assertEqual(f.getvalue().count("pass "+str(p)),6)
        with self.assertRaises(ValueError):
            twin.report(trials(2)[1:])

    def test_branches(self):
        rows=[[r,key,i,branch.SHAPES[i%6],[[12,5,6][branch.ENGINES.index(key)]]*3]
              for r,order in enumerate(branch.ORDERS) for key in order for i in branch.schedule(r)]
        with redirect_stdout(StringIO()) as f:
            branch.review(rows)
        self.assertEqual(len(rows),144)
        self.assertEqual(f.getvalue().count("replay/auto 2.0 auto wins 12 of 12"),12)
        for bad in (rows[1:],rows[::-1],rows+[rows[-1]]):
            with self.assertRaises(ValueError):
                branch.review(bad)
        for shape,t in [((1,1,1),[1]*3),(branch.SHAPES[0],[1,2,float("nan")])]:
            rows[0][-2:]=[shape,t]
            with self.assertRaises(ValueError):
                branch.review(rows)


if __name__=="__main__":
    unittest.main()
