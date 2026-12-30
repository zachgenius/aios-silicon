"""Independent unpruned enumeration and accounting tests for E316–318."""
from itertools import product
import re
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from witness import DOMAIN, EXAMPLES, TASKS, ALPHABET, target, tokenizer
from witness_review import (parse, accepts, schedule, Outcome, CAPTURE, OPS, records, verify)
from witness_table import compile_index, interpret, load, resolve


class Witness(unittest.TestCase):
    def test_parser(self):
        self.assertEqual(parse(".strip().replace(' ', \"\").upper()"),("strip",(" ",""),"upper"))
        for text in ("", ".strip().lower().upper().strip().lower()", ".replace('a','b')",
                     ".strip() + s", ".replace(' ', '__')", ".upper(); f()", ".strip(1)"):
            self.assertIsNone(parse(text))
        t = tokenizer()
        goal = tuple(target(("trim","small"),s) for s in DOMAIN)
        for a,b in ((".lower","strip"),(".strip","lower")):
            ids = t.encode("()."+b+"()\nignored").ids
            self.assertTrue(verify(ids,t,a,goal).hit)
            short = t.encode("()."+b+"()").ids
            self.assertFalse(verify(short,t,a,goal).hit)
            self.assertTrue(verify(short,t,a,goal,True).hit)

    def test_accounting(self):
        lanes = [Outcome(i,i==3,True) for i in (1,3,5,16)]
        self.assertEqual(schedule(lanes,1),(10,3,3,0,True))
        self.assertEqual(schedule(lanes,2),(14,4,2,4,True))
        self.assertEqual(schedule(lanes,4),(16,4,1,6,True))
        self.assertEqual(schedule(lanes,16),(64,16,1,54,True))
        self.assertEqual(schedule([Outcome(1,False,True)]*4,8),(32,8,1,28,False))
        with self.assertRaises(ValueError):
            schedule(lanes,3)

    def test_trace(self):
        with TemporaryDirectory() as tmp:
            path = type(CAPTURE)(tmp)/"bad"
            path.write_bytes(CAPTURE.read_bytes().replace(b"trial 0 4 2",b"trial 0 4 1",1))
            with self.assertRaisesRegex(ValueError,"identity"):
                list(records(path,tokenizer()))

    def test_all_programs(self):
        # Expand the whole grammar without state merging. Map intermediate
        # strings to indices over the alphabet closed under case conversion.
        words = ["".join(p) for n in range(4) for p in product(ALPHABET+"Ab",repeat=n)]
        index = {s:i for i,s in enumerate(words)}

        def reference(op,s):
            if op=="strip":
                return re.sub(r"^ +| +$","",s)
            if op in ("lower","upper"):
                a,b = ("AB","ab") if op=="lower" else ("ab","AB")
                return s.translate(str.maketrans(a,b))
            return s.translate({ord(op[0]):op[1]})

        trans = np.array([[index[reference(op,s)] for s in words] for op in OPS],dtype=np.uint16)
        original = np.array([index[s] for s in DOMAIN],dtype=np.uint16)
        check = {}
        branches = 0
        def walk(state,path):
            nonlocal branches
            for j,t in enumerate(trans):
                branches += 1
                nxt = t[state]
                key = nxt.tobytes()
                rep = path+(j,)
                if key not in check or len(rep)<len(check[key]):
                    check[key] = rep
                if len(rep)<4:
                    walk(nxt,rep)
        walk(original,())
        self.assertEqual(branches,sum(len(OPS)**k for k in range(1,5)))
        blob = compile_index()
        table = load(blob)
        self.assertEqual(sum(map(len,table.values())),len(check))
        for key,path in check.items():
            out = tuple(words[i] for i in np.frombuffer(key,dtype=np.uint16))
            signature = tuple(out[DOMAIN.index(s)] for s in EXAMPLES)
            self.assertIn(list(path),table[signature])
            self.assertTrue(accepts(interpret(path),out))
        print("exhaustive programs",branches,"distinct functions",len(check))
        for task in TASKS:
            key = tuple(target(task,s) for s in EXAMPLES)
            expected = tuple(target(task,s) for s in DOMAIN)
            path,n = resolve(table[key],expected)
            self.assertTrue(accepts(interpret(path),expected))
            if task==TASKS[-1]:
                self.assertGreater(n,1)


if __name__=="__main__":
    unittest.main()
