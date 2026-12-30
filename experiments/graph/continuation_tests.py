"""Regression and corruption cases for the E319–321 cost screen. No GPU required."""
from copy import deepcopy
import unittest
from continuation_review import (ROOT, GROUP, fixtures, read, native, grouped, replay, predict)


class Continuation(unittest.TestCase):
    def test_suffix(self):
        # Nearest occurrence wins a tie. A match may not extend past history.
        history = [3,5,7,3,5,9,3,5]
        self.assertEqual(predict(history,3),[9,3,5])
        self.assertEqual(predict(history,1),[9])
        self.assertEqual(predict(history,0),[])
        self.assertEqual(predict([1,2,1],7),[])
        self.assertEqual(predict([1,1,1],7),[1])

    def test_reserve(self):
        # The first output has already been selected. A speculative miss can
        # consume the single spare row, even at the first step.
        for mode in (4,8):
            self.assertEqual(replay([1]*16,[1]*64,mode),(32,63,31,31))
            self.assertEqual(replay([1]*16,[1]+[2]*63,mode),(63,64,1,0))
        # A constant stream has only one following ID at the nearest match.
        self.assertEqual(replay([1]*16,[1]*32,4),(16,31,15,15))
        seq = list(range(10))*4
        self.assertEqual(replay(seq[:20],seq[:32],4),(8,31,23,23))
        self.assertEqual(replay(seq[:20],seq[:32],8),(4,31,27,27))
        self.assertEqual(replay([1]*16,[1]*64,14),(16,63,47,47))
        self.assertEqual(replay([1]*16,[1]*64,18),(8,63,55,55))
        self.assertEqual(replay(seq[:20],(seq*2)[:64],8,uncapped=True),(8,63,55,55))
        self.assertEqual(replay(seq[:20],[0]+[22]*63,8,uncapped=True)[1],70)
        with self.assertRaises(ValueError):
            replay([1]*16,[1]*65,4)

    def test_evidence(self):
        data = fixtures()
        first,second = read(ROOT),read(GROUP)
        answers,gates,_ = native(first,data)
        grouped(second,data,answers,gates)
        for label,index,value in (("trial",-1,"bad"),("gate",5,"1"),("trial",4,"0"),
                                  ("feedback",7,"0"),("feedback",6,"-1"),("fixture",6,"bad"),
                                  ("exact",5,"0")):
            with self.subTest(label=label,index=index):
                direct = label in ("trial","gate")
                rows = deepcopy(first if direct else second)
                next(p for p in rows if p[0]==label)[index] = value
                with self.assertRaises(ValueError):
                    if direct:
                        native(rows,data)
                    else:
                        grouped(rows,data,answers,gates)
        row = next(p for p in second if p[0]=="feedback")
        for modified in (second+[row],[p for p in second if p!=row]):
            with self.assertRaises(ValueError):
                grouped(modified,data,answers,gates)


if __name__=="__main__":
    unittest.main()
