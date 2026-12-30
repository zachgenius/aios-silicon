"""Small regression and rejection cases for E312 and E313. No capture or GPU."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from ir import Value
from row_demand import classify, estimate
from work_budget import branches, read, RESULTS, single


class Work(unittest.TestCase):
    def test_dependency_closure(self):
        token,history,weight,x,kv,scores = [Value(j,(1,),"float32") for j in range(6)]
        graph = SimpleNamespace(inputs={"input_ids":token,"state_0":history},
                                constants={2:None},outputs={"score":scores,"cache":kv},
                                calls=[("linear",[token,weight],x,None),
                                       ("append",[history,x],kv,None),
                                       ("read",[kv,x],scores,None)])
        tags,needed,live = classify(graph)
        self.assertEqual(tags[x.slot],{"input_ids"})
        self.assertEqual(tags[scores.slot],{"input_ids","state_0"})
        self.assertEqual(needed,{0,1,2,3,4})
        self.assertEqual(live-needed,{5})
        graph.calls.reverse()
        with self.assertRaisesRegex(ValueError,"graph order"):
            classify(graph)

    def test_no_double_count(self):
        rows = [(0,(2,3),True,True,True,False),
                (1,(2,3),True,False,True,False),
                (2,(2,3),False,False,True,False),
                (3,(2,3),False,False,False,False),
                (4,(2,3),False,False,False,True)]
        self.assertEqual(estimate(rows,8,4,3),
                         dict(scheduled=28*12,unused=10*12,repeated=5*12,retained=13*12))
        self.assertEqual(estimate(rows,8,4,8)["repeated"],0)
        for args in ((7,4,1),(8,4,9),(8,4,0)):
            with self.assertRaisesRegex(ValueError,"workload"):
                estimate(rows,*args)
        with self.assertRaisesRegex(ValueError,"cache after stop"):
            estimate([(0,(2,3),True,True,False,False)],8,4,3)

    def test_budget(self):
        for file,review in (("2026-12-25-e311-time.txt",single),("2026-12-24-e257-expansion.txt",branches)):
            rows = read(RESULTS/file)
            with redirect_stdout(StringIO()) as out:
                review(rows)
            self.assertIn("1.2947" if review is single else "1.1874",out.getvalue())
            trial = next(p for p in rows if p[0]=="trial" and p[1:3] in (["0","wide"],["4096","4"]))
            for broken in (rows+[trial],[p for p in rows if p!=trial]):
                with redirect_stdout(StringIO()), self.assertRaises(ValueError):
                    review(broken)


if __name__=="__main__":
    unittest.main()
