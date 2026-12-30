"""Offline checks for the cross-machine comparison protocol."""
import hashlib
import struct
import unittest

import check_context as context
from check_text_panel import prompt

import check_feedback as feedback
from check_scale import CASES, TRIALS, summarize


class Protocol(unittest.TestCase):
    def setUp(self):
        self.runs = {key: [dict(ids=[7]*n, ticks=4_000_000, checksum=10)
                           for _,n in TRIALS] for key in ("native","guest","peer")}

    def test_warmup_and_units(self):
        for rows in self.runs.values():
            for row in rows[:len(CASES)]:
                row["ticks"] *= 100
        for entry in summarize(self.runs,[4.,4.]).values():
            self.assertEqual(entry["samples_ms"],[[1.]*3]*len(CASES))
            self.assertEqual(entry["greedy_equal"],[True]*len(CASES))

    def test_peer_difference_visible(self):
        for row in self.runs["peer"][::len(CASES)]:
            row["ids"][0] = 8
        peer = summarize(self.runs,[4.,4.])["peer"]
        self.assertEqual(peer["greedy_equal"],[False]+[True]*(len(CASES)-1))

    def test_corrupt_guest(self):
        self.runs["guest"][-1]["checksum"] += 1
        with self.assertRaisesRegex(ValueError,"AIOS mismatch"):
            summarize(self.runs,[4.,4.])

    def test_malformed_trial(self):
        with self.assertRaisesRegex(ValueError,"clocks"):
            summarize(self.runs,[4.,3.9])
        self.runs["peer"][-1]["ids"][0] += 1
        with self.assertRaisesRegex(ValueError,"unstable"):
            summarize(self.runs,[4.,4.])
        self.runs["peer"].pop()
        with self.assertRaisesRegex(ValueError,"incomplete"):
            summarize(self.runs,[4.,4.])


class LongContext(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(ids=[4]*n,ticks=4_000_000*n,first=4_000_000,checksum=7)
                   for _,n in context.cases(8192)]
        runs={k:context.summarize(self.rows) for k in context.CPUS}
        self.record=dict(capacity=8192,ghz=[4.,4.],runs=runs,files={},
                         history=hashlib.sha256(context.pack([4]*64)).hexdigest())

    def test_split(self):
        for capacity in (2048,4096,8192):
            warm,a,b=context.cases(capacity)
            self.assertEqual((len(warm[0]),warm[1]),(128,8))
            self.assertEqual(len(a[0])+a[1]-1,capacity)
            self.assertEqual(a,b)
        context.verify(self.record)
        self.assertEqual(context.times(self.record,"guest"),[(1.,1.,64.)]*2)
        self.rows[1]["first"]=self.rows[1]["ticks"]
        with self.assertRaisesRegex(ValueError,"split clock"):
            context.summarize(self.rows)

    def test_document_wire_format(self):
        for cap in (2048,4096,8192):
            ids=list(range(cap))
            panel,stream=prompt(ids,cap,cap)
            self.assertEqual(panel[0],(ids[:128],8))
            self.assertEqual(panel[1],panel[2])
            self.assertEqual(panel[1],(ids[:-63],64))
            self.assertEqual(stream,struct.pack(f"<{cap-63}I",*ids[:-63]))
            for invalid in (ids[:-1],ids+[0],[-1]+ids[1:],[cap]+ids[1:],[True]+ids[1:]):
                with self.assertRaisesRegex(ValueError,"text IDs"):
                    prompt(invalid,cap,cap)

    def test_reverse_identity(self):
        r=self.record
        with self.assertRaisesRegex(ValueError,"order"):
            context.verify(r,r)
        rev=dict(r,runs=dict(reversed(list(r["runs"].items()))))
        context.verify(rev,r)
        with self.assertRaisesRegex(ValueError,"reverse comparison"):
            context.verify(dict(rev,ubatch=2048),r)
        with self.assertRaisesRegex(ValueError,"microbatch"):
            context.verify(dict(r,ubatch=8193))
        rev["files"]={"program":"changed"}
        with self.assertRaisesRegex(ValueError,"reverse comparison"):
            context.verify(rev,r)
        with self.assertRaisesRegex(ValueError,"history drift"):
            context.verify(dict(r,history="wrong"))
        with self.assertRaisesRegex(ValueError,"clock disagreement"):
            context.verify(dict(r,ghz=[4.,float("nan")]))
        r["runs"]["guest"]["checksum"]+=1
        with self.assertRaisesRegex(ValueError,"guest drift"):
            context.verify(r)


class Feedback(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(ids=[i//2+7]*n,ticks=4_000_000*(n+40),checksum=5)
                   for _ in range(4) for i,(_,n) in enumerate(feedback.CASES)]

    def test_paired_deltas(self):
        self.rows[1]["ticks"]*=4
        record=feedback.summarize(self.rows,4.)
        self.assertEqual(record["ms_per_step"],[[1.]*3,[1.]*3])
        self.assertEqual(feedback.history(record["ids"]),b"\x07\0\0\0"*64+b"\x08\0\0\0"*64)

    def test_history_rejected(self):
        ids=[r["ids"] for r in self.rows[:4]]
        ids[1][5]=-1
        with self.assertRaisesRegex(ValueError,"history"):
            feedback.history(ids)
        ids[1][5]=0
        ids[2][0]=9
        with self.assertRaisesRegex(ValueError,"history"):
            feedback.history(ids)

    def test_bad_pair_or_clock(self):
        for ghz in (0,float("nan")):
            with self.assertRaisesRegex(ValueError,"samples"):
                feedback.summarize(self.rows,ghz)
        self.rows[1]["ticks"]=self.rows[0]["ticks"]
        with self.assertRaisesRegex(ValueError,"paired"):
            feedback.summarize(self.rows,4.)

    def test_terminal_drift(self):
        self.rows[-1]["checksum"]+=1
        with self.assertRaisesRegex(ValueError,"unstable"):
            feedback.summarize(self.rows,4.)


if __name__=="__main__":
    unittest.main()
