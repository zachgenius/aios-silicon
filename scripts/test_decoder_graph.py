"""Recompile a small two-shard checkpoint without the host capture stack."""
from base64 import b64encode
import json
from pathlib import Path
import platform
import tempfile
import unittest

import numpy as np

from runtime_rebuild import CAPACITY, fixture_graph, generate, reference
from decoder_graph import describe, envelope, sources, tensor, thaw
from ir import Value
from test_cli import call


def checkpoint(src, capacity=CAPACITY, *, hidden_width=None, divisor=None):
    for name in ("config.json", "tokenizer.json"):
        (src/name).write_text("{}")
    g = fixture_graph(capacity, hidden_width=hidden_width)
    bindings = {}
    for slot, a in g.constants.items():
        key = f"w{slot}"
        filename = key+".safetensors"
        bindings[slot] = (filename, key)
        data = (a.view("<u4") >> 16).astype("<u2").tobytes()
        header = json.dumps({key: dict(dtype="BF16", shape=a.shape,
                                       data_offsets=[0, len(data)])}).encode()
        header += b" " * (-len(header) % 8)
        (src/filename).write_bytes(len(header).to_bytes(8,"little")+header+data)
    if divisor is not None:
        scale = g.constant(np.asarray(divisor,dtype="<f4"))
        g.outputs["logits"] = g.point("div",g.outputs["logits"],scale)
    g.attrs.setdefault(g.calls[0][2].slot, {})["cpu_body"] = "must be dropped"
    return describe(g, sources(src), capacity, bindings)


class GraphTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = src = Path(tmp.name)
        self.graph = src/"graph.json"
        self.out = src/"compiled"
        self.d = checkpoint(src)
        self.graph.write_bytes(envelope(self.d))
        self.args = ["compile", src, "--graph", self.graph, "-o", self.out]

    def reject(self, reason):
        self.graph.write_bytes(envelope(self.d))
        call(*self.args, site=True, reject=reason)
        self.assertFalse(self.out.exists())

    def test_portable(self):
        self.assertNotIn(b"must be dropped", self.graph.read_bytes())
        g, cap = thaw(self.graph, self.src, sources(self.src))
        self.assertEqual(cap, CAPACITY)
        for a in g.constants.values():
            self.assertIsInstance(a.raw, np.memmap)
            self.assertFalse(a.raw.flags.writeable)
        call(*self.args, site=True)
        expected = self.src/"control"
        generate(expected)
        for name in ("program.inc","data.bin"):
            self.assertEqual((self.out/name).read_bytes(), (expected/name).read_bytes())

    def test_plan(self):
        args = ["plan", self.src, "--graph", self.graph]
        before = set(self.src.iterdir())
        plan = json.loads(call(*args, "--target", "q35-wide", site=True))
        self.assertEqual(plan["isa"], "avx2")
        self.assertEqual(set(self.src.iterdir()), before)
        self.assertEqual(plan["arena_bytes"], sum(plan[k+"_bytes"] for k in
                         ("cache", "scratch", "constant", "alignment")))
        call(*self.args, site=True)
        header = (self.out/"layout.h").read_text()
        self.assertIn(f'dataBytes={plan["arena_bytes"]};', header)
        self.assertEqual((self.out/"data.bin").stat().st_size,plan["constant_bytes"])
        tiny = self.src/"tiny.toml"
        tiny.write_text('architecture="x86_64"\nplatform="uefi"\nfeatures=["sse2"]\nmemory_mib=128\n')
        call(*args, "--target", tiny, site=True, reject="firmware reserve")
        call(*args, "--parallel", "--target", "m3-max", site=True, reject="require x86")

    def test_wider_prefill(self):
        args=["plan",self.src,"--graph",self.graph,"--parallel","--target","q35-wide","--prefill-tile"]
        a,b=[json.loads(call(*args,w,site=True)) for w in (4,8)]
        self.assertEqual(a["scratch_bytes"]*2,b["scratch_bytes"])
        self.assertEqual(b["prefill_tile"],8)
        for field in ("cache_bytes","constant_bytes","score_bytes","capacity"):
            self.assertEqual(a[field],b[field])
        call(*self.args,"--prefill-tile",8,site=True,reject="requires --parallel")
        call(*self.args,"--parallel","--prefill-tile",8,site=True)
        self.assertIn("promptWidth=8;",(self.out/"program.inc").read_text())
        self.assertIn(f'dataBytes={b["arena_bytes"]};',(self.out/"layout.h").read_text())

    def test_prompt_phases(self):
        args=["--parallel","--prefill-tile",32]
        plan=json.loads(call("plan",self.src,"--graph",self.graph,*args,"--target","q35-zmm",site=True))
        self.assertEqual(plan["isa"],"avx512f")
        self.assertEqual(plan["effective_prefill_tile"],32)
        fallback=json.loads(call("plan",self.src,"--graph",self.graph,*args,"--target","q35-wide",site=True))
        self.assertEqual(fallback["effective_prefill_tile"],8)
        self.assertEqual(fallback["arena_bytes"],plan["arena_bytes"])
        call(*self.args,*args,site=True)
        code=(self.out/"program.inc").read_text().split("static void prefill(")[1]
        self.assertEqual(code.count("prompt_lanes("),2)
        self.assertIn(f'dataBytes={plan["arena_bytes"]};',(self.out/"layout.h").read_text())
        if platform.system()=="Linux" and platform.machine()=="x86_64":
            native=self.src/"cpu"
            call("compile",self.out,"--target","linux","-o",native)
            for length in (3,7,8,12,15,16):
                seq=[i*7%32 for i in range(length)]
                n=CAPACITY+1-length
                tokens=call("run",native,"--ids",",".join(map(str,seq)),"--tokens",n)
                self.assertEqual(json.loads(tokens),reference(seq,n)[0])

    def test_corruption_and_source(self):
        self.graph.write_bytes(self.graph.read_bytes().replace(b'"version":1', b'"version":2'))
        call(*self.args, site=True, reject="graph checksum")
        (self.src/"tokenizer.json").write_text("changed")
        self.reject("checkpoint mismatch")

    def test_split_expert_storage(self):
        names = []
        for i, suffix in enumerate(("0.w1","0.w3","1.w1","1.w3")):
            key = "bank."+suffix+".weight"
            names.append(f"part{i}.safetensors")
            header = json.dumps({key:dict(dtype="F16",shape=[2,3],data_offsets=[0,12])}).encode()
            (self.src/names[-1]).write_bytes(len(header).to_bytes(8,"little")+header+
                                            np.full(6,i,dtype="<f2").tobytes())
        origin = sources(self.src)
        headers = {}
        def stack(shards,shape=(2,4,3)):
            ref = ["expert_stack","bank","gate_up",shards]
            return tensor(self.src,origin,headers,ref,Value(1,shape,"float32"))
        bound = stack(names)
        dest = self.src/"out.bin"
        with dest.open("wb") as out:
            bound.raw.tofile(out)
        self.assertEqual(bound.raw.nbytes,48)
        np.testing.assert_array_equal(np.fromfile(dest,dtype="<f2"),np.repeat(np.arange(4),6))
        with self.assertRaisesRegex(ValueError,"extent"):
            stack(names[:-1])
        with self.assertRaisesRegex(ValueError,"invalid tensor"):
            stack(names,(2,6,2))
        with self.assertRaisesRegex(ValueError,"missing tensor"):
            stack(names[::-1])
        headers[names[0]][1]["bank.0.w1.weight"]["dtype"]="BF16"
        with self.assertRaisesRegex(ValueError,"mixed expert"):
            stack(names)

    def test_expert_bank_layout(self):
        from decoder_graph import expert_keys
        from source_ops import Decoder
        from ir import Graph
        bank = Decoder.__new__(Decoder)
        bank.g, bank.ignored, bank.expert_layouts = Graph(), set(), {}
        prefix = "layer.mlp.experts"
        def add(role,marker):
            for name in expert_keys(prefix,role,2,marker):
                bank.keys[name]="part.safetensors"
        bank.keys={}
        add("gate_up","expert_projections")
        add("down","expert_stack")
        gate=bank.expert_weight(prefix+".gate_up",(2,4,3),"gate_up")
        self.assertEqual(bank.g.constants[gate.slot][0],"expert_projections")
        with self.assertRaisesRegex(ValueError,"mixed"):
            bank.expert_weight(prefix+".down",(2,3,2),"down")
        add("down","expert_projections")
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            bank.expert_weight(prefix+".down",(2,3,2),"down")

    def test_extent(self):
        self.d["calls"][0][1][0][1] = [1]
        self.reject("view size")

    def test_shard(self):
        self.d["constants"][0][1]["tensor"] = ["../shard.safetensors", "w"]
        self.reject("unknown tensor shard")

    def test_literal_and_shape(self):
        a = fixture_graph().constants[self.d["constants"][0][0]]
        self.d["constants"][0][1] = dict(literal=b64encode(a.tobytes()).decode("ascii"))
        self.graph.write_bytes(envelope(self.d))
        g, _ = thaw(self.graph, self.src, sources(self.src))
        np.testing.assert_array_equal(g.constants[self.d["constants"][0][0]], a)
        self.d["constants"][0][1] = dict(literal="")
        self.reject("literal extent")

    def test_invalid_tensor_span(self):
        name, _ = self.d["constants"][0][1]["tensor"]
        shard = self.src/name
        shard.write_bytes(shard.read_bytes()[:-1])
        self.d["source"] = sources(self.src)
        self.reject("invalid tensor binding")

    def circular(self):
        config = dict(num_hidden_layers=1, max_position_embeddings=64,
                      num_attention_heads=1, hidden_size=16, sliding_window=CAPACITY)
        (self.src/"config.json").write_text(json.dumps(config))
        self.d.update(version=2, capacity=64, source=sources(self.src))
        self.graph.write_bytes(envelope(self.d))

    def test_compact(self):
        self.circular()
        call(*self.args, site=True)
        meta = json.loads((self.out/"guest.json").read_text())
        self.assertEqual((meta["capacity"], meta["cache_rows"]), (64, CAPACITY))
        self.assertEqual(meta["link_args"][2], 2*CAPACITY*16*4)
        self.assertIn(f"j%={CAPACITY};", (self.out/"program.inc").read_text())

    @unittest.skipUnless(platform.system()=="Linux" and platform.machine()=="x86_64", "Linux x86 guest")
    def test_compact_generation(self):
        self.circular()
        call(*self.args, "--target", "linux", site=True)
        prompt = [(i*7+i//3)%32 for i in range(41)]
        seq = prompt.copy()
        for _ in range(24):
            seq.extend(reference(seq[-CAPACITY:], 1)[0])
        expected = seq[len(prompt):]
        self.assertNotEqual(expected, reference(prompt,24)[0])
        run = ["run", self.out, "--ids", ",".join(map(str,prompt)), "--tokens", 24]
        self.assertEqual(json.loads(call(*run)),expected)
        self.assertEqual(json.loads(call(*run, "--eos", expected[4])),expected[:5])
        call(*run[:-1],25,reject="generation length")

    def test_swapped_circular_pair(self):
        self.circular()
        calls = {op:args for op,args,_,_ in self.d["calls"]}
        k,v = calls["cache_scores"],calls["cache_values"]
        k[1],v[1] = v[1],k[1]
        self.reject("inconsistent circular KV pair")

    def test_attention_proofs(self):
        from cache_views import lower_attention
        from state import transition
        # An extra mask consumer, an alternate softmax axis and swapped
        # banks must all refuse the optimized schedule before emission.
        for defect in ("mask","axis","swap","scores","unpaired"):
            g = fixture_graph(128)
            pairs = transition(g,128,window=True)
            calls = {op:(args,out) for op,args,out,_ in g.calls}
            soft = calls["softmax"][1]
            raw = calls["cache_scores"][1]
            if defect=="mask":
                g.point("neg",g.inputs["mask"])
            if defect=="axis":
                g.attrs[soft.slot]["axis"] = 1
            if defect=="swap":
                for i,(op,args,out,body) in enumerate(g.calls):
                    if op in ("cache_scores","cache_values"):
                        other = "cache_scores" if op=="cache_values" else "cache_values"
                        g.calls[i] = op,(args[0],calls[other][0][1],args[2]),out,body
            if defect=="scores":
                g.point("neg",raw)
            if defect=="unpaired":
                g.emit("cache_scores",calls["cache_scores"][0],raw.shape,None)
            for mode in ("blocked","fused"):
                with self.subTest(defect=defect,mode=mode), self.assertRaises(ValueError):
                    lower_attention(g,pairs,mode)

    def test_attention_scale(self):
        from cache_views import lower_attention
        from decoder_graph import BoundTensor
        from state import transition
        for fmt,bits in (("float32",np.inf),("bf16",0x7f80),("fp16",0xfc00)):
            g = fixture_graph(128)
            scale = g.constant(np.float32(1))
            if fmt=="float32":
                g.constants[scale.slot]=np.float32(bits)
            else:
                g.constants[scale.slot]=BoundTensor(fmt,np.array([bits],dtype="<u2"))
            i = next(i for i,c in enumerate(g.calls) if c[0]=="add")
            name,(raw,mask),out,body = g.calls[i]
            scaled = g.point("mul",raw,scale)
            g.calls[i] = name,(scaled,mask),out,body
            g.calls.insert(i,g.calls.pop())
            for mode in ("blocked","fused"):
                with self.subTest(fmt=fmt,mode=mode),self.assertRaisesRegex(ValueError,"non-finite attention scale"):
                    lower_attention(g,transition(g,128,window=True),mode)

    def test_attention_schedule(self):
        opts = ["--parallel","--prefill-tile",32,"--attention","blocked"]
        args = ["plan",self.src,"--graph",self.graph]
        self.graph.write_bytes(envelope(checkpoint(self.src,129)))
        call(*args,*opts,site=True,reject="multiple of 16")
        self.graph.write_bytes(envelope(checkpoint(self.src,128)))
        call(*args,"--attention","blocked",site=True,reject="tile 32")
        plan = json.loads(call(*args,*opts,site=True))
        self.assertEqual(plan["attention"],"blocked")
        self.assertEqual(plan["cache_bytes"],2*128*16*4)
        call(*self.args,*opts,site=True)
        program=(self.out/"program.inc").read_text()
        self.assertIn("#define AIOS_PREFIX 1",program)
        self.assertIn("key_scores<16,128,true>",program)
        if platform.system()=="Linux" and platform.machine()=="x86_64":
            native = self.src/"cpu"
            call("compile",self.out,"--target","linux","-o",native)
            for length,n in ((1,8),(15,1),(16,2),(17,3),(31,3),(32,4),(33,3),(65,64),(128,1)):
                prompt=[(i*7+i//3)%32 for i in range(length)]
                output = call("run",native,"--ids",",".join(map(str,prompt)),"--tokens",n)
                self.assertEqual(json.loads(output),reference(prompt,n)[0])

    def test_projection_auto(self):
        self.graph.write_bytes(envelope(checkpoint(self.src,128,hidden_width=256)))
        target=self.src/"target.toml"
        base=Path(__file__).resolve().parents[1]/"experiments/baremetal/targets/linux-zmm.toml"
        target.write_text('microarchitecture = "zen5"\n'+base.read_text())
        args=["plan",self.src,"--graph",self.graph,"--parallel","--projection","auto"]
        call(*args,"--target",target,site=True,reject="tile 32")
        args.extend(["--prefill-tile",32])
        plan=json.loads(call(*args,"--target",target,site=True))
        self.assertEqual(plan["projection"],"zen5")
        self.assertEqual(plan["layer_rows"],[128])
        self.assertEqual(plan["scheduled_matrices"],0)
        self.assertEqual(plan["striped_matrices"],0)
        plain=json.loads(call(*args,"--target",base,site=True))
        self.assertEqual(plain["projection"],"register")
        self.assertEqual(plain["arena_bytes"],plan["arena_bytes"])
        if platform.system()=="Linux" and platform.machine()=="x86_64":
            call(*self.args,"--parallel","--projection","auto","--prefill-tile",32,"--target",target,site=True)
            if "avx512f" in Path("/proc/cpuinfo").read_text().split():
                ids=[i%32 for i in range(65)]
                result=call("run",self.out,"--ids",",".join(map(str,ids)),"--tokens",4)
                self.assertEqual(json.loads(result),reference(ids,4)[0])

    def test_projection_layout_proof(self):
        from projection_layout import schedule
        from types import SimpleNamespace
        def choose(n,k,*,tied=False,fmt="bf16",bias=False):
            v=Value(0,(n,k),"float32")
            x=Value(1,(1,1,k),"float32")
            y=Value(2,(1,1,n),"float32")
            args=[x,v]+([Value(3,(n,),"float32")] if bias else [])
            calls=[("linear",args,y,None),("linear",[y,v if tied else x],x,None)]
            g=SimpleNamespace(calls=calls,outputs={})
            return schedule(g,{0:(fmt,SimpleNamespace(shape=(n*k,)))})
        self.assertEqual(choose(1024,1024),{0:(False,1)})
        self.assertEqual(choose(1024,2048),{0:(True,2)})
        self.assertEqual(choose(4096,2048),{0:(True,1)})
        self.assertEqual(choose(2048,5632),{0:(False,1)})
        self.assertEqual(choose(4096,2048,tied=True),{})
        self.assertEqual(choose(4096,2048,fmt="fp16"),{})
        self.assertEqual(choose(4096,2048,bias=True),{})
        self.assertEqual(choose(4095,2048),{})
        self.assertEqual(choose(256,16),{})

    def test_projection_round_trip(self):
        import hashlib
        from projection_layout import write_stripes
        from check_attention import canonical_digest
        n,k=1032,1024
        words=np.arange(n*k,dtype="<u2")
        raw=b"prefix"+words.tobytes()+b"suffix"
        path=self.src/"data.bin"
        with path.open("wb") as f:
            f.write(b"prefix")
            write_stripes(f,words,n,k)
            f.write(b"suffix")
        self.assertEqual(path.stat().st_size,len(raw))
        self.assertNotEqual(path.read_bytes(),raw)
        meta={"stripes":[[6,n,k]]}
        self.assertEqual(canonical_digest(self.src,meta),hashlib.sha256(raw).hexdigest())
        with path.open("r+b") as f:
            f.seek(6)
            f.write(b"x")
        self.assertNotEqual(canonical_digest(self.src,meta),hashlib.sha256(raw).hexdigest())
        with self.assertRaisesRegex(ValueError,"stripe span"):
            canonical_digest(self.src,{"stripes":[[6,n,k],[6,n,k]]})

    def test_register_projection(self):
        self.graph.write_bytes(envelope(checkpoint(self.src,128,hidden_width=3072)))
        opts = ["--parallel","--prefill-tile",32,"--projection","register"]
        args = ["plan",self.src,"--graph",self.graph]
        call(*args,"--projection","register",site=True,reject="static tile 32")
        call(*args,*opts,"--target","linux",site=True,reject="AVX-512F")
        plan = json.loads(call(*args,*opts,"--target","linux-zmm",site=True))
        self.assertEqual(plan["projection"],"register")
        call(*self.args,*opts,site=True)
        program = (self.out/"program.inc").read_text()
        self.assertIn("#define AIOS_REGISTER_FOLD 1",program)
        self.assertIn("project<3072,16,false,4,4>",program)
        self.assertIn("project<16,3072,false,4,2>",program)
        self.assertEqual(program.count("project<"),2)  # Terminal scores stay single-row.
        self.assertEqual(json.loads((self.out/"guest.json").read_text())["projection"],"register")
        if platform.system()=="Linux" and platform.machine()=="x86_64":
            call("compile",self.out,"--target","linux","-o",self.src/"cpu",reject="AVX-512F")

    def test_target_peak(self):
        self.graph.write_bytes(envelope(checkpoint(self.src,128)))
        opts = ["--parallel","--prefill-tile",32,"--attention","shared"]
        args = ["plan",self.src,"--graph",self.graph]
        base=Path(__file__).resolve().parents[1]/"experiments/baremetal/targets/linux-zmm.toml"
        target=self.src/"target.toml"
        self.assertEqual(json.loads(call(*args,*opts,"--target",base,site=True))["attention_peak"],"scalar")
        call(*self.args,*opts,site=True)
        for mode,rows in (("avx512",1),("avx512-asm",1),("avx512",4)):
            extra="attention_rows = 4\n" if rows==4 else ""
            target.write_text(base.read_text()+f'\n[kernels]\nattention_peak = "{mode}"\n'+extra)
            call(*args,"--target",target,site=True,reject="requires shared")
            plan=json.loads(call(*args,*opts,"--target",target,site=True))
            self.assertEqual(plan["attention_peak"],mode)
            self.assertEqual(plan["attention_rows"],rows)
            if platform.system()=="Linux" and platform.machine()=="x86_64":
                dest=self.src/f"{mode}-{rows}"
                call("compile",self.out,"--target",target,"-o",dest)
                manifest=json.loads((dest/"aios.json").read_text())
                self.assertEqual(manifest["profile"]["kernels"]["attention_peak"],mode)
                self.assertEqual(manifest["profile"]["kernels"].get("attention_rows",1),rows)
                if "avx512f" in Path("/proc/cpuinfo").read_text().split():
                    ids=[i%32 for i in range(67)]
                    out=call("run",dest,"--ids",",".join(map(str,ids)),"--tokens",2)
                    self.assertEqual(json.loads(out),reference(ids,2)[0])

    def test_rotary_proof(self):
        from types import SimpleNamespace
        from prompt_tiles import rotary_runs
        full=(1,4,1,64)
        half=(1,4,1,32)
        def val(slot,shape=full):
            return Value(slot,shape,"float32")
        x=val(0)
        c,s=(val(i,(1,1,1,64)) for i in (1,2))
        lo,hi,neg=(val(i,half) for i in (4,5,6))
        base,cat,prod,out=map(val,(3,7,8,9))
        pos=Value(10,(1,),"int64")
        old,bank=(val(i,(1,4,128,64)) for i in (11,12))
        ops=[("mul",[x,c],base),("slice",[x],lo),("slice",[x],hi),("neg",[hi],neg),
             ("cat",[neg,lo],cat),("mul",[cat,s],prod),("add",[base,prod],out),
             ("index_copy",[old,pos,out],bank)]
        attrs={4:dict(axis=3,start=0,step=1),5:dict(axis=3,start=32,step=1),
               7:dict(axis=3),12:dict(key_block=True)}
        g=SimpleNamespace(calls=[(*row,None) for row in ops],inputs={"position":pos},
                          outputs={"key":bank},attrs=attrs)
        slots=[dict(storage="float32") for _ in range(13)]
        def prove():
            return rotary_runs(g,slots,lambda v:v.slot*262144,lambda v:f"p{v.slot}")
        self.assertTrue(prove()[0][2])
        g.outputs["raw"]=out
        self.assertFalse(prove()[0][2])
        g.outputs["part"]=hi
        self.assertEqual(prove(),{})
        del g.outputs["part"]
        self.assertEqual(rotary_runs(g,slots,lambda v:0,str),{})
        attrs[5]["start"]=0
        self.assertEqual(prove(),{})
        attrs[5]["start"]=32
        slots[2]["storage"]="bf16"
        self.assertEqual(prove(),{})
        slots[2]["storage"]="float32"
        g.calls[4][1].reverse()
        self.assertEqual(prove(),{})

    def test_terminal_side_effects(self):
        from types import SimpleNamespace
        from prompt_tiles import terminal_lane
        def graph(extra):
            ops=["cache_scores","normalized_values",extra,"linear"]
            calls=[(op,[],Value(i,(1,),"float32"),None) for i,op in enumerate(ops)]
            return SimpleNamespace(calls=calls,outputs={"scores":calls[-1][2]})
        slots=[{} for _ in range(4)]
        for op in ("index_copy","embedding","unknown"):
            self.assertIsNone(terminal_lane(graph(op),slots))
        g=graph("add")
        self.assertEqual(terminal_lane(g,slots),2)
        g.outputs["saved"]=g.calls[1][2]
        self.assertIsNone(terminal_lane(g,slots))
        slots[2]["persistent"]=True
        self.assertIsNone(terminal_lane(graph("add"),slots))

    def test_feedback_heads(self):
        from typed_ops import kernel
        def lower(mode,heads=8,parallel=True,enabled=True):
            q=Value(0,(1,heads,1,64),"float32")
            scores=Value(1,(1,heads,1,512),"float32")
            bank=Value(2,(1,2,512,64),"float32")
            pos=Value(3,(1,),"int64")
            source,dest=(q,scores) if mode=="cache_scores" else (scores,q)
            attrs={"key_block":True,"live_only":True} if mode=="cache_scores" else {"proven":True}
            return kernel("work",mode,[source,bank,pos],dest,attrs,("float32","float32","int64"),
                          context=512,parallel=parallel,feedback_heads=enabled)
        for op in ("normalized_values","cache_scores"):
            code=lower(op)
            self.assertIn("if(c[0]>=256){attention_heads<8>",code)
            self.assertIn("else{for(uint i=0;i<8;",code)
            self.assertNotIn("attention_heads",lower(op,enabled=False))
            self.assertNotIn("attention_heads",lower(op,heads=2))
            with self.assertRaisesRegex(ValueError,"independent"):
                lower(op,parallel=False)

    def test_feedback_plan(self):
        self.graph.write_bytes(envelope(checkpoint(self.src,512)))
        base=Path(__file__).resolve().parents[1]/"experiments/baremetal/targets/linux-zmm.toml"
        profile=self.src/"heads.toml"
        profile.write_text(base.read_text()+'\n[kernels]\nattention_peak="avx512"\nattention_rows=4\nprefill="avx512"\nfeedback="heads"\n')
        opts=["--parallel","--prefill-tile",32,"--projection","register"]
        args=["plan",self.src,"--graph",self.graph,"--target",profile,*opts]
        call(*args,site=True,reject="feedback heads require")
        plan=json.loads(call(*args,"--attention","shared",site=True))
        self.assertTrue(plan["feedback_heads"])
        if platform.system()=="Linux" and platform.machine()=="x86_64":
            call(*self.args,*opts,"--attention","shared",site=True)
            call("compile",self.out,"--target",profile,"-o",self.src/"bad",reject="fixed at capture")

    def test_kv_auto(self):
        from unittest.mock import patch
        base=Path(__file__).resolve().parents[1]/"experiments/baremetal/targets/linux-zmm.toml"
        profile=self.src/"auto.toml"
        opts='\n[kernels]\nattention_peak="avx512"\nattention_rows=4\nprefill="avx512"\nfeedback="heads"\nkv_tile="auto"\n'
        for zen,width,capacity,result in ((True,128,4096,64),(False,128,4096,0),
                                          (True,64,4096,0),(True,128,2048,0)):
            with self.subTest(zen=zen,width=width,capacity=capacity),patch("runtime_rebuild.WIDTH",width):
                profile.write_text(('microarchitecture="zen5"\n' if zen else '')+base.read_text()+opts)
                desc=checkpoint(self.src,capacity)
                (self.src/"config.json").write_text(json.dumps(dict(max_position_embeddings=capacity)))
                desc["source"]=sources(self.src)
                self.graph.write_bytes(envelope(desc))
                args=["plan",self.src,"--graph",self.graph,"--target",profile,"--parallel",
                      "--prefill-tile",32,"--projection","auto","--attention","shared"]
                self.assertEqual(json.loads(call(*args,site=True))["kv_tile"],result)

    def test_kv_tile_plan(self):
        from unittest.mock import patch
        base=Path(__file__).resolve().parents[1]/"experiments/baremetal/targets/linux-zmm.toml"
        profile=self.src/"kv.toml"
        profile.write_text(base.read_text()+'\n[kernels]\nattention_peak="avx512"\nattention_rows=4\nprefill="avx512"\nfeedback="heads"\nkv_tile=64\n')
        opts=["--parallel","--prefill-tile",32,"--projection","register","--attention","shared"]
        args=["plan",self.src,"--graph",self.graph,"--target",profile,*opts]
        self.graph.write_bytes(envelope(checkpoint(self.src,2048)))
        call(*args,site=True,reject="depth 128")
        with patch("runtime_rebuild.WIDTH",64):
            self.graph.write_bytes(envelope(checkpoint(self.src,2048)))
            self.assertEqual(json.loads(call(*args,site=True))["kv_tile"],64)
        with patch("runtime_rebuild.WIDTH",128):
            self.graph.write_bytes(envelope(checkpoint(self.src,1024)))
            call(*args,site=True,reject="capacity >=2048")
            self.graph.write_bytes(envelope(checkpoint(self.src,2048)))
            plan=json.loads(call(*args,site=True))
            self.assertEqual(plan["kv_tile"],64)
            if platform.system()=="Linux" and platform.machine()=="x86_64":
                call(*self.args,*opts,"--target",profile,site=True)
                program=(self.out/"program.inc").read_text()
                self.assertIn("shared_scores<128,2048,promptStride/4,4,64>",program)
                self.assertIn("shared_values<128,2048,promptStride/4,2,64>",program)
                self.assertEqual(json.loads((self.out/"guest.json").read_text())["kv_tile"],64)
                if "avx512f" in Path("/proc/cpuinfo").read_text().split():
                    ids=[(7*i+i//3)%32 for i in range(1089)]
                    out=call("run",self.out,"--ids",",".join(map(str,ids)),"--tokens",2)
                    self.assertEqual(json.loads(out),reference(ids,2)[0])

    def test_prefill_profile(self):
        self.graph.write_bytes(envelope(checkpoint(self.src,128)))
        base=Path(__file__).resolve().parents[1]/"experiments/baremetal/targets/linux-zmm.toml"
        profile=self.src/"prefill.toml"
        opts=["--parallel","--prefill-tile",32,"--attention","shared"]
        args=["plan",self.src,"--graph",self.graph,"--target",profile,*opts]
        call(*self.args,*opts,"--projection","register",site=True)
        for mode in ("avx512","avx512-asm"):
            profile.write_text(base.read_text()+f'\n[kernels]\nattention_peak = "avx512"\nattention_rows = 4\nprefill = "{mode}"\n')
            call(*args,site=True,reject="requires register")
            plan=json.loads(call(*args,"--projection","register",site=True))
            self.assertEqual(plan["prefill"],mode)
            if platform.system()=="Linux" and platform.machine()=="x86_64":
                dest=self.src/mode
                call("compile",self.out,"--target",profile,"-o",dest)
                if "avx512f" in Path("/proc/cpuinfo").read_text().split():
                    for n in (2,31,32,33,34,64,67,126):
                        ids=[i%32 for i in range(n)]
                        out=call("run",dest,"--ids",",".join(map(str,ids)),"--tokens",3)
                        self.assertEqual(json.loads(out),reference(ids,3)[0])

    def test_shared_attention(self):
        self.graph.write_bytes(envelope(checkpoint(self.src,128)))
        opts = ["--parallel","--prefill-tile",32,"--attention","shared"]
        args = ["plan",self.src,"--graph",self.graph]
        call(*args,*opts,"--target","linux",site=True,reject="AVX-512F")
        call(*self.args,*opts,site=True)
        code=(self.out/"program.inc").read_text()
        self.assertIn("shared_scores<16,128,",code)
        self.assertIn("shared_values<16,128,",code)
        self.assertEqual(code.count("attention_heads<"),2)
        self.assertEqual(json.loads((self.out/"guest.json").read_text())["attention"],"shared")
        if platform.system()=="Linux" and platform.machine()=="x86_64":
            dest=self.src/"cpu"
            call("compile",self.out,"--target","linux","-o",dest,reject="AVX-512F")
            call("compile",self.out,"--target","linux-zmm","-o",dest)
            if "avx512f" in Path("/proc/cpuinfo").read_text().split():
                for length,n in ((2,3),(15,2),(16,1),(31,4),(32,2),(33,3),(65,64),(128,1)):
                    prompt = [(i*7+i//3)%32 for i in range(length)]
                    output = call("run",dest,"--ids",",".join(map(str,prompt)),"--tokens",n)
                    self.assertEqual(json.loads(output),reference(prompt,n)[0])

    def test_fused_attention(self):
        from cache_views import lower_attention
        from state import transition
        g = fixture_graph(128)
        new = lower_attention(g,transition(g,128,window=True),"fused")
        transition(new,128,window=True)
        self.assertTrue(all(len(args)<=4 for _,args,_,_ in new.calls))
        self.assertEqual([op for op,_,_,_ in new.calls if op in
                          ("prefix_softmax","normalized_values","cache_values","softmax")],
                         ["normalized_values"])
        self.graph.write_bytes(envelope(checkpoint(self.src,128)))
        opts = ["--parallel","--prefill-tile",32,"--attention","fused"]
        call(*self.args,*opts,site=True)
        program = (self.out/"program.inc").read_text()
        self.assertIn("normalized_values<16,128>",program)
        self.assertIn("#define AIOS_PREFIX 1",program)
        self.assertNotIn("dstRow",program)
        if platform.system()=="Linux" and platform.machine()=="x86_64":
            native = self.src/"cpu"
            call("compile",self.out,"--target","linux","-o",native)
            for length,n in ((1,8),(15,1),(16,2),(17,3),(31,3),(32,4),(33,3),(65,64),(128,1)):
                prompt = [(i*7+i//3)%32 for i in range(length)]
                output = call("run",native,"--ids",",".join(map(str,prompt)),"--tokens",n)
                self.assertEqual(json.loads(output),reference(prompt,n)[0])

    def test_window_boundary(self):
        from source_ops import config_for, cache_rows
        cfg = dict(num_hidden_layers=3, num_attention_heads=1, hidden_size=16,
                   max_position_embeddings=64, sliding_window=8, use_sliding_window=True)
        def rows(start):
            (self.src/"config.json").write_text(json.dumps(dict(cfg,max_window_layers=start)))
            return cache_rows(config_for(self.src,32),32)
        self.assertEqual(rows(1),[32,8,8])
        self.assertEqual(rows(0),[8,8,8])
        for bad in (False, -1, 3):
            with self.assertRaisesRegex(ValueError,"window boundary"):
                rows(bad)
        cfg["use_sliding_window"]=False
        self.assertEqual(rows(1),[32,32,32])

    def test_arena_bounds(self):
        from build import arena_geometry
        gib = 1 << 30
        def arena(size, wide=False):
            return arena_geometry(size-16384, size, 0, size-16384, 4, wide=wide)["dataBytes"]
        self.assertEqual(arena(3*gib), 3*gib)
        self.assertEqual(arena(6*gib, True), 6*gib)
        for size, wide in ((3*gib+16384, False), (6*gib+16384, True)):
            with self.assertRaisesRegex(ValueError, "guest address space"):
                arena(size, wide)

    def test_scaled_terminal_row(self):
        self.graph.write_bytes(envelope(checkpoint(self.src,64,divisor=8)))
        call(*self.args,"--parallel","--prefill-tile",32,site=True)
        self.assertNotIn("#define AIOS_REGISTER_FOLD", (self.out/"program.inc").read_text())
        if platform.system()=="Linux" and platform.machine()=="x86_64":
            from check_source_capture import response
            native = self.src/"cpu"
            call("compile",self.out,"--target","linux","-o",native)
            for length in (1,31,32,33,63,64):
                ids = [(7*i+i//3)%32 for i in range(length)]
                expected = reference(ids,1)[1]/8
                np.testing.assert_allclose(response(native,ids,32),expected,atol=1e-5,rtol=0)

    def test_extended_prefill(self):
        # Same fixture tensors, with a full 2048-row cache and long request ABI.
        self.graph.write_bytes(envelope(checkpoint(self.src, 2048)))
        args = ["--parallel", "--prefill-tile", 32]
        plan = json.loads(call("plan", self.src, "--graph", self.graph, *args,
                               "--target", "q35-large-zmm", site=True))
        self.assertEqual((plan["capacity"], plan["effective_prefill_tile"], plan["memory_mib"]),
                         (2048, 32, 6144))
        call(*self.args, *args, site=True)
        self.assertIn("#ifndef AIOS_LONG_REQUEST", (self.out/"program.inc").read_text())
        if platform.system()=="Linux" and platform.machine()=="x86_64":
            native = self.src/"cpu"
            call("compile", self.out, "--target", "linux", "-o", native)
            for length, n in ((511,3),(512,2),(513,1),(1985,64),(2047,2),(2048,1)):
                prompt = [(i*7+i//3)%32 for i in range(length)]
                run = ["run", native, "--ids", ",".join(map(str,prompt)), "--tokens"]
                self.assertEqual(json.loads(call(*run,n)), reference(prompt,n)[0])
            call(*run,2,reject="generation length")

    def test_xl_request(self):
        from compare import request_abi
        for size in (2049,4096,8192):
            self.assertEqual(request_abi(dict(capacity=size)).size,8261*4)
        with self.assertRaisesRegex(ValueError,"request capacity"):
            request_abi(dict(capacity=8193))
        self.d = checkpoint(self.src,8192)
        self.reject("graph capacity mismatch")
        cfg = self.src/"config.json"
        cfg.write_text(json.dumps(dict(max_position_embeddings=8192)))
        self.d.update(source=sources(self.src),capacity=8193)
        self.reject("graph capacity mismatch")
        self.d.update(capacity=8192)
        self.graph.write_bytes(envelope(self.d))
        call(*self.args, site=True)
        program = (self.out/"program.inc").read_text()
        self.assertIn("#ifndef AIOS_XL_REQUEST",program)
        self.assertNotIn("#ifndef AIOS_LONG_REQUEST",program)
        target = {("Linux","x86_64"):"linux",("Darwin","arm64"):"m3-max"}.get(
            (platform.system(),platform.machine()))
        if target:
            native = self.src/"cpu"
            call("compile", self.out, "--target", target, "-o", native)
            for length,n in ((2049,2),(4096,1),(8129,64),(8192,1)):
                prompt = [(i*7+i//3)%32 for i in range(length)]
                run = ["run",native,"--ids",",".join(map(str,prompt)),"--tokens"]
                self.assertEqual(json.loads(call(*run,n)),reference(prompt,n)[0])
            call(*run,2,reject="generation length")

    def test_extended_abi(self):
        from compare import request_abi
        self.circular()
        cfg = json.loads((self.src/"config.json").read_text())
        cfg.update(max_position_embeddings=2048)
        (self.src/"config.json").write_text(json.dumps(cfg))
        self.d.update(capacity=2049,source=sources(self.src))
        self.reject("capacity mismatch")
        self.d.update(capacity=2048)
        self.graph.write_bytes(envelope(self.d))
        native = platform.system()=="Linux" and platform.machine()=="x86_64"
        call(*self.args,"--target","linux" if native else "portable", site=True)
        meta=json.loads((self.out/"guest.json").read_text())
        self.assertEqual(request_abi(meta).size,2117*4)
        self.assertEqual(request_abi(dict(capacity=512)).size,581*4)
        if native:
            prompt=[(i*7+i//3)%32 for i in range(2048)]
            run=["run",self.out,"--ids",",".join(map(str,prompt)),"--tokens"]
            self.assertEqual(json.loads(call(*run,1)),reference(prompt[-CAPACITY:],1)[0])
            call(*run,2,reject="generation length")

    def test_compact_guards(self):
        self.circular()
        call(*self.args, "--parallel", "--prefill-tile", 4, site=True, reject="single-row")
        self.d["version"] = 1
        self.reject("token ABI")
        self.d.update(version=2, capacity=CAPACITY)
        self.reject("smaller window")

    def test_fixed_capacity(self):
        call(*self.args, "--capacity", CAPACITY+1, site=True, reject="capacity mismatch")
        self.assertFalse(self.out.exists())

    def test_operation_and_attributes(self):
        self.d["calls"][-1][0] = "unsupported"
        self.reject("unsupported operation")
        self.d["calls"][0][-1]["body"] = "untyped"
        self.reject("graph operation")

    def test_read_before_write(self):
        self.d["calls"][0][1][0] = self.d["outputs"][0][1]
        self.reject("read before write")


if __name__ == "__main__":
    unittest.main()
