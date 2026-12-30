"""Exercise the exact score contract and reject corrupted trial records offline."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import unittest
from verifier_replay import Path, vm, certificate, holdout, load, replay, work


class Replay(unittest.TestCase):
    def test_prefix(self):
        paths = ((4,5,6),(4,5,8,9))
        self.assertEqual(work(paths,0),(0,0))
        self.assertEqual(work(paths,1),(3,3))
        self.assertEqual(work(paths,2),(4,4))
        self.assertEqual(work(paths,3),(5,4))
        self.assertEqual(work(((4,5),(4,5,6)),3),(3,3))
        self.assertEqual(work(((4,5),(6,5)),3),(4,2))

    def test_witnesses(self):
        # Even one affordable unordered pair leaves both role assignments open.
        job = vm.Job((1,2,3,4),(1,2,5,6),3,("a","b"))
        self.assertEqual(certificate(job,[0]*8),3)
        self.assertEqual(certificate(vm.replace(job,cap=2),[0]*8),0)
        with self.assertRaisesRegex(ValueError,"distinct"):
            certificate(vm.replace(job,prompts=("a","a")),[0]*8)
        with self.assertRaisesRegex(ValueError,"inconclusive"):
            certificate(job,[0]*4+[100000.0,0,0,0])

    @unittest.skipUnless(Path("results/2026-12-25-e315-holdout.txt").is_file(), "optional replay data")
    def test_fresh(self):
        with redirect_stdout(StringIO()):
            cases = holdout()
            data = load(Path("results/2026-12-25-e315-holdout.txt"),"holdout")
            counts = replay("holdout",cases,data)
            self.assertEqual(len(cases),48)
            self.assertEqual(counts["eligible"],32)
            self.assertEqual(counts["calls"],96)
            for k in ("depth","nodes"):
                self.assertEqual(counts[k],counts["required_"+k])
                self.assertLessEqual(counts["equal_hits_"+k],counts["oracle_"+k])
                self.assertLessEqual(counts["oracle_"+k],counts[k])
            # Shifting labels must leave the exact work and winner oracle unchanged.
            changed = [(job,vm.PAIRS[(vm.PAIRS.index(g)+1)%12],s) for job,g,s in cases]
            other = replay("holdout",changed,data)
            for k in ("calls","required_nodes","oracle_nodes","required_depth","oracle_depth"):
                self.assertEqual(other[k],counts[k])
            for policy,index,replacement in (("neural",1,"10"),("routed",7,"0"),
                                              ("symbolic",-1,"3"),("neural",9,"16")):
                with self.subTest(policy=policy,field=index):
                    bad = deepcopy(data)
                    bad[policy][0][index] = replacement
                    with self.assertRaises(ValueError):
                        replay("holdout",cases,bad)
            data["partial"].pop()
            with self.assertRaisesRegex(ValueError,"coverage"):
                replay("holdout",cases,data)


if __name__=="__main__":
    unittest.main()
