"""Exercise the offline reviewer with synthetic schedules and invalid traces."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from resident_review import blocks,choices,confirm_order,peer_trials,review,sequence,values


def timing(mode,k):
    time=[21.,20.9,20.]
    if mode=="timeline":
        t=10. if k>1 else 0.
        time+=[19.-t,0.,t,1.,.1,.2,0.,.1,.9,0.,.6,.01]
    return time


def example(test,r,delay,work=0,peers=(),mode="timeline",k=1):
    return dict(test=test,round=r,prefix=r%2,mode=mode,outputs=k,deadline=delay,
                elapsed=delay,busy=21.*len(peers),peers=list(peers),work=work,
                other=[timing("base",work) for _ in peers],setup=timing(mode,1),
                first=timing(mode,k),second=timing(mode,k))


class Validate(unittest.TestCase):
    def review(self,data):
        with redirect_stdout(StringIO()):
            review(data)

    def test_order(self):
        rows=[sequence(r,range(6)) for r in range(6)]
        self.assertTrue(all(len(set(slot))==6 for slot in zip(*rows)))
        self.assertEqual(Counter(a for row in rows for a in zip(row,row[1:])),
                         Counter(permutations(range(6),2)))

    def test_coverage(self):
        trials=[example("boundary",r,d) for r in range(6)
                for d in sequence(r,(625,875,1000,1125,1500,2000))]
        self.review(trials)
        with self.assertRaisesRegex(ValueError,"boundary order"):
            self.review(trials[:-1])

    def test_peer_budget(self):
        trials=[]
        for block in range(4):
            counts=Counter({i:1 for i in range(6)})
            for r,d,k,peers in peer_trials(block):
                counts[0]+=3
                counts.update(peers)
                trials.append(example("peers",r,d,k,peers))
            self.assertLessEqual(max(counts.values()),64)
        self.review(trials)
        trials[-1]["peers"][0]=0
        with self.assertRaisesRegex(ValueError,"peer coverage"):
            self.review(trials)

    def test_block_fairness(self):
        trials=[example("blocks",r,d,mode=m,k=33) for r,m,ds in blocks() for d in ds]
        self.review(trials)
        trials[0]["mode"]="llama"
        with self.assertRaisesRegex(ValueError,"block order"):
            self.review(trials)

    def test_residency(self):
        trials=[]
        for r,s,m,k in choices("hold"):
            for j in range(2):
                x=example("hold",r,1500,mode=m,k=k)
                x.update(setting=s,prefix=(r+j)%2)
                trials.append(x)
        self.review(trials)
        trials[0]["setting"]="commands"
        with self.assertRaisesRegex(ValueError,"residency coverage"):
            self.review(trials)

    def test_repeated_residency(self):
        trials=[]
        for r,s,m,k in choices("cycle"):
            for j in range(3):
                x=example("cycle",r,1500,mode=m,k=k)
                x.update(setting=s,prefix=(r+j)%2,position=j)
                trials.append(x)
        self.review(trials)
        trials[2]["position"]=1
        with self.assertRaisesRegex(ValueError,"residency coverage"):
            self.review(trials)

    def test_confirmation(self):
        trials=[]
        for r,engine,m,_ in confirm_order():
            for j in range(3):
                x=example("confirm",r,1500,mode=m,k=33)
                x.update(engine=engine,prefix=(r+j)%2,position=j,repeat_ms=875.)
                trials.append(x)
        self.assertEqual(Counter(x["engine"] for x in trials),{"base":18,"queue":18,"llama":18})
        self.review(trials)
        with self.assertRaisesRegex(ValueError,"confirmation order"):
            self.review(trials[:-1])
        with self.assertRaisesRegex(ValueError,"confirmation order"):
            self.review([dict(trials[0],engine="queue")]+trials[1:])
        with self.assertRaisesRegex(ValueError,"confirmed workload"):
            self.review([dict(trials[0],repeat_ms=10.)]+trials[1:])

    def test_bad_times(self):
        for i,bad in ((0,float("nan")),(3,17.),(5,1.),(11,-1.)):
            t=timing("timeline",1)
            t[i]=bad
            with self.assertRaises(ValueError):
                values("timeline",t,1)
        with self.assertRaisesRegex(ValueError,"arrival time"):
            self.review([dict(example("idle",0,125),elapsed=50.)])


if __name__=="__main__":
    unittest.main()
