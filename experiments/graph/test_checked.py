"""Cross-backend spatial coverage and checks against accidental publication."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import capture
import compile_checked as checked
from ir import Graph,spatial


class Windows(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=torch.nn.BatchNorm2d(6)
        self.norm.running_mean.copy_(torch.arange(6)*.1)
        self.norm.running_var.copy_(torch.arange(6)+1)
        self.grouped=torch.nn.Conv2d(4,6,(2,3),groups=2)
        self.depth=torch.nn.Conv2d(6,12,3,padding=1,groups=6)

    def forward(self,x):
        y=self.norm(self.grouped(F.pad(x,(2,1,1,0),value=-.25)))
        z=F.hardtanh(self.depth(y),-.3,.4)
        return y,z,F.max_pool2d(z,(2,3)),F.adaptive_avg_pool2d(z,(3,4))


class Gates(unittest.TestCase):
    @torch.no_grad()
    def test_spatial(self):
        torch.manual_seed(97)
        model=Windows().eval()
        samples=[dict(x=torch.randn(2,4,8,9)) for _ in range(2)]
        refs=[checked.reference(model,s) for s in samples]
        g=capture.capture(model,samples[0])
        with tempfile.TemporaryDirectory(dir="build/capture") as tmp:
            root=Path(tmp)/"image"
            checked.build(g,root,archive=True)
            checked.verify(root,g,[dict(x=s["x"].numpy()) for s in samples],refs)

    @torch.no_grad()
    def test_checked_math(self):
        class Arithmetic(torch.nn.Module):
            def forward(self,x):
                return F.silu(x),torch.rsqrt((x*x).mean(dim=-1)+1e-6),x@x.transpose(0,1)
        module=Arithmetic().eval()
        samples=[dict(x=torch.linspace(-a,a,514).reshape(2,257)) for a in (.5,1.)]
        ep=torch.export.export(module,(),kwargs=samples[0],strict=False).run_decompositions({})
        g=capture.lower_export(ep,samples[0],checked_math=True)
        self.assertEqual(sum("cpu_body" in attrs for attrs in g.attrs.values()),2)
        with tempfile.TemporaryDirectory(dir="build/capture") as tmp:
            root=Path(tmp)/"image"
            checked.build(g,root,archive=True)
            checked.verify(root,g,[dict(x=s["x"].numpy()) for s in samples],
                           [checked.reference(module,s) for s in samples])

    @torch.no_grad()
    def test_refined_math(self):
        from source_order import apply
        class Probe(torch.nn.Module):
            def forward(self,x,s,t):
                return (x.mean(-1,True),s.mean(-1,True),t.mean(-1,True),
                        torch.rsqrt(x),F.silu(s))
        torch.manual_seed(420)
        module=Probe().eval()
        samples=[]
        for _ in range(2):
            x=torch.exp(torch.rand(8,576)*12-6)
            s=torch.randn(8,1024)*5
            s[0,:8]=torch.tensor([-100.,-80.,-40.,-0.,.5,40.,80.,100.])
            samples.append(dict(x=x,s=s,t=torch.rand(8,257)))
        ep=torch.export.export(module,(),kwargs=samples[0],strict=False).run_decompositions({})
        g=capture.lower_export(ep,samples[0],checked_math=True)
        apply(g,"refined")
        self.assertEqual(sum("totals[16]" in body for _,_,_,body in g.calls),2)
        refs=[checked.reference(module,s) for s in samples]
        with tempfile.TemporaryDirectory(dir="build/capture") as tmp:
            root=Path(tmp)/"image"
            checked.build(g,root,archive=True)
            report=checked.verify(root,g,[{k:v.numpy() for k,v in s.items()} for s in samples],refs)
            for device in ("cpu","gpu"):
                for row in report[device]:
                    self.assertEqual(row[0]["max_abs"],0)
                    self.assertEqual(row[1]["max_abs"],0)

    @torch.no_grad()
    def test_fill(self):
        class Fill(torch.nn.Module):
            def forward(self,x,m,v):
                return x.masked_fill(m==0,v),x.masked_fill(m==1,-3.0)
        model=Fill()
        inputs=[dict(x=torch.arange(6,dtype=torch.float32).reshape(2,3),
                     m=torch.tensor([[0,j,1]]),v=torch.tensor(2.5+j)) for j in (0,1)]
        g=capture.capture(model,inputs[0])
        with tempfile.TemporaryDirectory(dir="build/capture") as tmp:
            root=Path(tmp)/"image"
            checked.build(g,root,archive=True)
            checked.verify(root,g,[{k:v.numpy() for k,v in s.items()} for s in inputs],
                           [checked.reference(model,s) for s in inputs])
        with self.assertRaisesRegex(ValueError,"masked fill"):
            capture.lower_op(g,"masked_fill",(g.inputs["x"],g.inputs["m"],0),{},(2,3),"float32")

    def test_checked_step_publication(self):
        # Small random fixture for the positive publication path only.
        import json
        from transformers import LlamaConfig,LlamaForCausalLM
        torch.manual_seed(427)
        cfg=LlamaConfig(vocab_size=64,hidden_size=32,intermediate_size=64,
                        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                        max_position_embeddings=32)
        with tempfile.TemporaryDirectory(dir="build/capture") as temp:
            source=Path(temp)/"source"
            dest=Path(temp)/"image"
            LlamaForCausalLM(cfg).eval().save_pretrained(source,safe_serialization=True)
            samples=[]
            for i,ids in enumerate(([3,6,7],[2,4])):
                samples.append(Path(temp)/f"{i}.npz")
                np.savez(samples[-1],input_ids=np.asarray([ids],dtype=np.int64))
            checked.compile_checked(source,dest,samples,context=4,refined=True)
            self.assertFalse((dest/"audit").exists())
            report=json.loads((dest/"verification.json").read_text())
            self.assertEqual(report["cache_contract"],"strict")
            self.assertEqual(report["records"],14)
            self.assertEqual(report["state_tensors"],4)
            self.assertEqual((dest/"sample.bin").stat().st_size,14*16)
            for device in ("cpu","gpu"):
                self.assertLessEqual(max(report[device].values()),1e-4)

            import checked_state
            original=checked_state.incremental

            def corrupt(*args):
                steps=original(*args)
                steps[0][-1][1][0].flat[0]+=1
                return steps

            rejected=Path(temp)/"rejected"
            with patch.object(checked_state,"incremental",side_effect=corrupt):
                with self.assertRaisesRegex(ValueError,"cached verification exceeded"):
                    checked.compile_checked(source,rejected,samples,context=4,refined=True,
                                            fill_context=True,cache_contract="incremental")
            self.assertFalse(rejected.exists())

    def test_prompt_prefix(self):
        from emit import prompt_prefix
        g=Graph()
        a=g.input("a",(1,),"float32")
        b=g.point("add",a,a)
        c=g.point("mul",a,b)
        d=g.point("add",c,c)
        self.assertEqual(prompt_prefix(g.calls,{b.slot:a.slot}),1)
        self.assertEqual(prompt_prefix(g.calls,{b.slot:a.slot,d.slot:c.slot}),3)
        op,args,out,body=g.calls[1]
        g.calls[1]=(op,args,out,body+"bad(err);")
        self.assertEqual(prompt_prefix(g.calls,{b.slot:a.slot}),2)
        with self.assertRaisesRegex(ValueError,"missing prompt store"):
            prompt_prefix(g.calls,{99:a.slot})

    def test_autonomous_bounds(self):
        from checked_replay import reply,request,NO_EOS
        self.assertEqual(len(request(0,[1,2],3)),24)
        reply(b"2 0 1 2 2 1 17 34",[17,34],NO_EOS,1)
        for invalid in (b"2 0 1 2 2 1 17 35",b"2 0 2 2 2 1 17 34",b"2 1 1 2 2 1 17 34"):
            with self.assertRaisesRegex(ValueError,"generation mismatch"):
                reply(invalid,[17,34],NO_EOS,1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for context,fill in ((8,False),(17,True)):
                with self.assertRaisesRegex(ValueError,"autonomous replay"):
                    checked.compile_checked(root,root/"bad",context=context,autonomous=True,fill_context=fill)
                self.assertFalse((root/"bad").exists())

    def test_cache_contract(self):
        from checked_state import numeric_verdict
        self.assertEqual(numeric_verdict([1.1e-4],[1e-4]),dict(strict=False,incremental=True))
        for i in range(4):
            errors=[0.]*4
            errors[i]=1.01e-4
            self.assertFalse(any(numeric_verdict([0.],errors).values()))
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            numeric_verdict([np.nan],[0.])

    @torch.no_grad()
    def test_position_tables(self):
        import subprocess
        from compiler import pack
        class Angles(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("frequency",torch.tensor([.1,2.,4.]))
            def forward(self,x,position):
                angles=position.float()*self.frequency
                return (angles.sin(),angles.cos(),(angles+x).sin())
        model=Angles()
        samples=[dict(x=torch.tensor([float(i)]),position=torch.tensor([i])) for i in range(4)]
        ep=torch.export.export(model,(),kwargs=samples[0],strict=False).run_decompositions({})
        g=capture.lower_export(ep,samples[0],position_capacity=4)
        ops=[op for op,_,_,_ in g.calls]
        self.assertEqual(ops.count("embedding"),2)
        self.assertEqual(ops.count("sin"),1)
        self.assertIn("mul",ops)  # shared by a runtime input
        with tempfile.TemporaryDirectory(dir="build/capture") as tmp:
            root=Path(tmp)/"image"
            checked.build(g,root,archive=True)
            checked.verify(root,g,[{k:v.numpy() for k,v in s.items()} for s in samples],
                           [checked.reference(model,s) for s in samples])
            for index in (-1,4):
                bad=pack(g,dict(x=np.zeros(1,dtype="f"),position=np.array([index],dtype="int64")))
                for device in ("cpu","gpu"):
                    run=subprocess.run([root/"run",device],input=bad,capture_output=True,timeout=30)
                    self.assertNotEqual(run.returncode,0)
                    self.assertEqual(run.stdout,b"")
                    self.assertIn(b"index outside tensor",run.stderr)
        with self.assertRaisesRegex(ValueError,"capacity"):
            capture.lower_export(ep,samples[0],position_capacity=65)

    @torch.no_grad()
    def test_ordered_softmax(self):
        import subprocess
        from source_order import ordered_softmax
        rng=torch.Generator().manual_seed(434)
        g=Graph(checked_math=True)
        x=g.input("scores",(16,1024,16),"float32")
        g.outputs["out"]=g.reduce("softmax",x,-1)
        other=Graph(checked_math=True)
        other.reduce("softmax",other.value((8,1024,8),"float32"),1)
        other.reduce("softmax",other.value((2,17),"float32"),-1)
        self.assertEqual(ordered_softmax(other),0)
        self.assertEqual(ordered_softmax(g),1)
        data=torch.randn(x.shape,generator=rng)*3
        ref=torch.zeros_like(data)
        for j,row in enumerate(data):
            row[:,j+1:]=torch.finfo(torch.float32).min
            row[0,0]=1000
            ref[j,:,:j+1]=row[:,:j+1].contiguous().softmax(-1)
        with tempfile.TemporaryDirectory(dir="build/capture") as tmp:
            root=Path(tmp)/"image"
            checked.build(g,root,archive=True)
            for device in ("cpu","gpu"):
                p=subprocess.run([root/"run",device],input=data.numpy().tobytes(),capture_output=True,
                                 check=True,timeout=60)
                a=np.frombuffer(p.stdout,"<f4").reshape(x.shape)
                diff=np.abs(a-ref.numpy())
                print(device,"short softmax",a.size,"different",int(np.count_nonzero(diff)),
                      "max",float(diff.max()))
                self.assertLessEqual(diff.max(),2e-7)
                self.assertTrue(np.all(a[ref.numpy()==0]==0))

    @torch.no_grad()
    def test_short_attention(self):
        import subprocess
        from compiler import pack
        from source_order import short_attention

        class Score(torch.nn.Module):
            def forward(self,q,keys,row,position):
                updated=torch.index_copy(keys,2,position,row)
                return q@updated.transpose(2,3),q@keys.transpose(2,3)

        rng=torch.Generator().manual_seed(435)
        for width in (64,128):
            sample=dict(q=torch.randn(1,64,1,width,generator=rng),
                        keys=torch.randn(1,64,16,width,generator=rng),
                        row=torch.randn(1,64,1,width,generator=rng),position=torch.tensor([0]))
            ep=torch.export.export(Score(),(),kwargs=sample,strict=False).run_decompositions({})
            g=capture.lower_export(ep,sample,checked_math=True)
            self.assertEqual(short_attention(g),(1,0))
            payload=[]
            refs=[]
            for n in range(1,17):
                sample["position"].fill_(n-1)
                payload.append(pack(g,{k:v.numpy() for k,v in sample.items()}))
                live=torch.cat([sample["keys"][:,:,:n-1],sample["row"]],2)
                refs.append((sample["q"]@live.transpose(2,3)).numpy())
            with tempfile.TemporaryDirectory(dir="build/capture") as tmp:
                root=Path(tmp)/"image"
                checked.build(g,root,archive=True)
                for device in ("cpu","gpu"):
                    p=subprocess.run([root/"run",device],input=b"".join(payload),capture_output=True,
                                     check=True,timeout=60)
                    scores=np.frombuffer(p.stdout,"<f4").reshape(16,2,1,64,1,16)
                    for n,ref in enumerate(refs,1):
                        self.assertEqual(scores[n-1,0,...,:n].tobytes(),ref.tobytes(),(device,width,n))
                    print(device,"exact live scores",width,sum(r.size for r in refs))

    @torch.no_grad()
    def test_affine_math(self):
        import subprocess
        from source_order import apply,single_row
        from compiler import pack
        g=Graph(checked_math=True)
        rng=torch.Generator().manual_seed(438)
        data={}
        refs={}
        for n in (64,128,256,512,1024):
            x=torch.randn(16,n,generator=rng)
            w,b=torch.randn(2,n,generator=rng)
            name=f"norm{n}"
            data[name]=x.numpy()
            a=g.input(name,x.shape,"float32")
            args=(a,[n],g.constant(w.numpy()),g.constant(b.numpy()),1e-5)
            g.outputs[name]=capture.lower_op(g,"layer_norm",args,{},x.shape,"float32")
            refs[name]=F.layer_norm(x,(n,),w,b,1e-5).numpy()
        x=torch.randn(65536,generator=rng)*2
        data["gelu"]=x.numpy()
        g.outputs["gelu"]=g.point("gelu",g.input("gelu",x.shape,"float32"))
        refs["gelu"]=F.gelu(x).numpy()
        x=torch.randn(1,1,512,generator=rng)
        w=torch.randn(256,512,generator=rng).half().float()
        b=torch.randn(256,generator=rng)
        data["bias"]=x.numpy()
        g.outputs["bias"]=g.matmul(g.input("bias",x.shape,"float32"),g.constant(w.numpy()),
                                    g.constant(b.numpy()),linear=True)
        refs["bias"]=F.linear(x,w,b).numpy()
        apply(g,"refined")
        self.assertEqual(single_row(g),1)
        with tempfile.TemporaryDirectory(dir="build/capture") as tmp:
            root=Path(tmp)/"image"
            checked.build(g,root,archive=True)
            for device in ("cpu","gpu"):
                p=subprocess.run([root/"run",device],input=pack(g,data),capture_output=True,
                                 check=True,timeout=90)
                offset=0
                for name,ref in refs.items():
                    got=np.frombuffer(p.stdout,"<f4",count=ref.size,offset=offset).reshape(ref.shape)
                    offset+=ref.nbytes
                    print(device,name,"different",int((got!=ref).sum()),"peak",float(np.abs(got-ref).max()))
                    self.assertTrue(np.array_equal(got,ref),name)
                self.assertEqual(offset,len(p.stdout))

    def test_single_row_selection(self):
        from source_order import single_row
        g=Graph(checked_math=True)
        for m,n,k,bias in [(1,32,128,False),(2,32,128,False),(1,32,129,False),
                           (1,31,128,False),(1,32,128,True)]:
            x=g.value((1,m,k),"float32")
            w=g.value((n,k),"float32")
            g.matmul(x,w,g.value((n,),"float32") if bias else None,linear=True)
        before=g.calls.copy()
        self.assertEqual(single_row(g),2)
        self.assertNotEqual(before[0],g.calls[0])
        self.assertEqual(before[1:-1],g.calls[1:-1])
        self.assertIn("c[i]",g.calls[-1][-1])

    def test_compact(self):
        from optimize import checked_compact
        g=Graph(checked_math=True)
        x=g.input("x",(1,4),"float32")
        s=g.input("s",(),"float32")
        y=g.point("mul",x,s)
        z=g.point("mul",x,y)
        g.outputs["z"]=g.permute(z,[1,0])
        compact=checked_compact(g)
        self.assertEqual([x[0] for x in compact.calls],["ordered_mul_pair"])
        self.assertEqual(compact.outputs["z"].shape,(4,1))
        g.outputs["y"]=y
        self.assertEqual(len(checked_compact(g).calls),2)

    def test_ordered_simd_selection(self):
        from source_order import single_row,ordered_projection
        g=Graph(checked_math=True)
        for k in (64,65):
            g.matmul(g.value((1,1,k),"float32"),g.value((32,k),"float32"),linear=True)
        self.assertEqual(single_row(g,simd=True),1)
        _,args,out,_=g.calls[0]
        self.assertTrue(g.attrs[out.slot]["ordered_simd"])
        self.assertNotIn("ordered_simd",g.attrs.get(g.calls[1][2].slot,{}))
        self.assertIsNone(ordered_projection(args,out,("float32","float32")))
        self.assertIn("half4",ordered_projection(args,out,("float32","fp16")))
        self.assertIsNone(ordered_projection(args,out,("float32","q8_0")))
        self.assertIn("simd_shuffle",ordered_projection(args,out,("float32","bf16")))

    def test_incremental_history(self):
        from checked_state import check_history,compare_writes
        a=np.zeros((1,2,2,4),dtype=np.float32)
        old=a[:,:,:1].copy()
        a[:,:,1]=1
        check_history([a],[old],1)
        a[0,1,0,3]=-0.
        with self.assertRaisesRegex(ValueError,"history changed"):
            check_history([a],[old],1)
        with self.assertRaisesRegex(ValueError,"extent"):
            check_history([old],[old],1)
        first={}
        ref=a[:,:,1:].copy()
        ref[0,1,0,2]=3
        compare_writes([old,a[:,:,1:]],[old,ref],0,1,first)
        self.assertEqual(first["limit"]["kind"],"V")
        self.assertEqual(first["limit"]["lane"],2)
        self.assertEqual(first["limit"]["head"],1)

    def test_state_audit(self):
        from checked_state import requests,validate_bank,prepare_steps
        samples=[dict(input_ids=torch.tensor([[1,2]])),dict(input_ids=torch.tensor([[3]]))]
        order,payload=requests(samples)
        self.assertEqual(len(order),10)
        self.assertEqual(len(payload),160)
        self.assertEqual(order[-1],(1,0,2))
        order,payload=requests(samples,8)
        self.assertEqual(len(order),32)
        self.assertEqual(order[-1],(1,0,7))
        self.assertEqual(np.frombuffer(payload,dtype="<i8")[1::2].tolist().count(-1),26)
        with self.assertRaisesRegex(ValueError,"request limit"):
            requests(samples,17)
        layout=[(0,(1,1,3,2))]
        cache=np.zeros((1,1,3,2),dtype="f")
        cache[:,:,0]=1
        expected=[cache[:,:,:1].copy()]
        self.assertEqual(validate_bank(cache.tobytes(),layout,expected,0),(0.,0.))
        cache[:,:,0]=2
        self.assertEqual(validate_bank(cache.tobytes(),layout,expected,0),(1.,1.))
        cache[:,:,2]=1
        with self.assertRaisesRegex(ValueError,"unused"):
            validate_bank(cache.tobytes(),layout,expected,0)
        with self.assertRaisesRegex(ValueError,"feedback"):
            prepare_steps(None,samples,2)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            prepare_steps(None,samples[:1]*2,4)

    def test_reject_bad_groups(self):
        for groups in (0,2,3):
            g=Graph()
            x=g.input("x",(1,4,4,4),"float32")
            w=g.input("w",(5,2,1,1),"float32")
            with self.assertRaisesRegex(ValueError,"convolution"):
                spatial(g,"Conv",[x,w],{"group":groups})

    def test_reject_modes(self):
        g=Graph()
        x=g.input("x",(1,4,4,4),"float32")
        for op,args in (("pad",([0,1,0,0],"reflect")),("pad",([-1,1,0,0],)),
                        ("max_pool2d",([2,2],[],[0,0],[1,1],True)),
                        ("linalg_norm",(2,[1,2],True))):
            with self.assertRaises(ValueError):
                capture.lower_op(g,op,(x,*args),{},x.shape,x.dtype)

    def test_reject_statistics(self):
        class Stats(torch.nn.Module):
            def forward(self,x):
                v=torch.ones(4)
                return torch.ops.aten._native_batch_norm_legit_no_training.default(
                    x,v,v,v,v,.1,1e-5)[1]
        with self.assertRaisesRegex(ValueError,"statistics"):
            capture.capture(Stats(),{"x":torch.randn(2,4,2,2)})

    def test_mismatches(self):
        ref=np.array([1.,1.000001],dtype=np.float32)
        out=Graph().input("out",ref.shape,"float32")
        for values,msg in (([1,2],"drift"),([np.nan,0],"nonfinite"),([1.000001,1],"argmax")):
            with self.assertRaisesRegex(ValueError,msg):
                checked.compare(np.array(values,dtype=np.float32).tobytes(),[(ref,True)],[out])

    def test_unknown_contract(self):
        model=SimpleNamespace(main_input_name="other",config=None)
        with self.assertRaisesRegex(ValueError,"samples"):
            checked.probes(model,Path("."))

    def test_failed_verification_leaves_no_image(self):
        with tempfile.TemporaryDirectory(dir="build/capture") as tmp:
            src=Path(tmp)
            dst=src/"image"
            paths=[src/"a.npz",src/"b.npz"]
            for i,p in enumerate(paths):
                np.savez(p,x=np.full((1,4,8,9),i,dtype=np.float32))
            with patch.object(capture,"load",return_value=Windows().eval()), \
                 patch.object(checked,"verify",side_effect=ValueError("failed GPU check")):
                with self.assertRaisesRegex(ValueError,"failed GPU check"):
                    checked.compile_checked(src,dst,paths)
                self.assertEqual(set(src.iterdir()),set(paths))
                with self.assertRaisesRegex(ValueError,"distinct"):
                    checked.compile_checked(src,dst,paths[:1]*2)
                dst.mkdir()
                with self.assertRaisesRegex(ValueError,"already exists"):
                    checked.compile_checked(src,dst,paths)


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
