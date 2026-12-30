"""Small symbolic examples test use/definition edges and call signatures."""
import ast
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/"experiments"/x)
                for x in ("freestanding","graph")]
from operator_contracts import intrinsic
from sparse_capture import Parameter, SparseFlow, classify


NORM = """
def normalize(layer, value):
    "A local description is irrelevant to the result."
    fp = value.to(torch.float)
    second = torch.square(fp).mean(-1, keepdim=True)
    adjusted = second + layer.variance_epsilon
    return layer.weight * (fp * torch.rsqrt(adjusted)).to(value.dtype)
"""
ROTATE = """
def position(left, right, c, s, axis=1):
    c0 = c.unsqueeze(axis)
    s0 = s.unsqueeze(axis)
    return left*c0 + rotate_half(left)*s0, right*c0 + rotate_half(right)*s0
"""
ATTENTION = """
def attend(layer, a, b, v, bias, scaling, dropout=0.0, **opts):
    sim = a @ b.transpose(2, 3)
    probability = nn.functional.softmax(sim*scaling + bias, dtype=torch.float, dim=-1)
    weights = nn.functional.dropout(probability.to(a.dtype), training=layer.training, p=dropout)
    combined = weights.matmul(v)
    return combined.transpose(1, 2).contiguous(), weights
"""


def recognize(name, text):
    return intrinsic(name,ast.parse(text).body[0])


class ContractTests(unittest.TestCase):
    def rejects(self, name, text, changes):
        for old,new in changes:
            with self.subTest(change=old):
                self.assertIn(old,text)
                with self.assertRaisesRegex(ValueError,"unreviewed operator definition"):
                    recognize(name,text.replace(old,new))

    def test_sparse_router(self):
        code = """
def route(obj, row):
    z = F.linear(row.reshape(-1, 16), obj.matrix)
    vals, ids = torch.topk(F.softmax(z.float(), dim=-1), obj.width, dim=-1)
    vals /= vals.sum(dim=-1, keepdim=True)
    return z, vals, ids
"""
        def recognize_router(text, width):
            fn = ast.parse(text).body[0]
            fields = dict(matrix=Parameter("layer.matrix",(5,16)), width=width)
            flow = SparseFlow(classify(fn),fn,fields)
            self.assertEqual(flow.recognize(fn,16),fields["matrix"])
            return flow.experts,flow.k
        for k in (1,3,5):
            self.assertEqual(recognize_router(code,k),(5,k))
        for k in (0,6,True):
            with self.assertRaises(ValueError):
                recognize_router(code,k)
        for old,new in (("keepdim=True","keepdim=False"),("vals, ids","ids, vals"),
                        ("dim=-1","dim=0"),("obj.width","obj.width, sorted=False")):
            with self.assertRaises(ValueError):
                recognize_router(code.replace(old,new,1),2)

    def test_select_then_normalize(self):
        code = """
def choose(obj, row):
    z = F.linear(row, obj.matrix).float()
    values, ids = z.topk(obj.width, dim=-1)
    return z, torch.softmax(values, dim=-1).type_as(row), ids
"""
        def route(text):
            fn=ast.parse(text).body[0]
            fields=dict(matrix=Parameter("matrix",(32,16)),width=8)
            flow=SparseFlow(classify(fn),fn,fields)
            flow.recognize(fn,16)
            return flow.route_op
        self.assertEqual(route(code),"top_experts")
        self.assertEqual(route(code.replace("torch.softmax(values, dim=-1)","values.softmax(dim=-1)")),
                         "top_experts")
        for old,new in (("topk(obj.width, dim=-1)","topk(obj.width, dim=0)"),
                        ("values, ids","ids, values"),("values, dim=-1","values, dim=0"),
                        ("torch.softmax(values, dim=-1)","values"),
                        ("torch.softmax(values, dim=-1)","torch.softmax(z, dim=-1)")):
            with self.assertRaises(ValueError):
                route(code.replace(old,new))

    def test_selective_geometry(self):
        from selective import configure, operation
        cfg=dict(hidden_size=768,intermediate_size=1536,time_step_rank=48,state_size=16,
                 conv_kernel=4,hidden_act="silu",use_bias=False,use_conv_bias=True,
                 residual_in_fp32=True,num_hidden_layers=24)
        configure(cfg)
        self.assertEqual(cfg["layer_types"],["recurrent"]*24)
        for field,value in (("conv_kernel",33),("time_step_rank",0),("residual_in_fp32",False),
                            ("layer_types",["recurrent"]),("hidden_act","relu")):
            with self.assertRaises(ValueError):
                configure({**cfg,field:value})
        row=(1,1,16)
        history=(1,16,4)
        state=(1,16,8)
        for op,inputs,out,count in (
            ("conv_history",[history,row],history,16),
            ("depthwise_silu",[history,(16,1,4),(16,)],row,16),
            ("softplus",[row],row,16),
            ("selective_state",[state,(16,8),row,state],state,128),
            ("state_readout",[state,(1,1,8),row,(16,)],row,16)):
            formats=["float32"]*len(inputs)
            self.assertEqual(operation(op,inputs,out,formats)[0],count)
            with self.assertRaises(ValueError):
                operation(op,inputs,out,["fp16"]+formats[1:])
            with self.assertRaises(ValueError):
                operation(op,inputs[:-1]+[(1,1,17)],out,formats)

    def test_conditional_mass(self):
        code = """
def choose(obj, x):
    logits = F.linear(x.reshape(-1, 16), obj.w)
    p = F.softmax(logits, dtype=torch.float, dim=-1)
    a, b = torch.topk(p, 1, dim=-1)
    if obj.rescale:
        a /= a.sum(dim=-1, keepdim=True)
    return logits, a.to(logits.dtype), b
"""
        def check_mode(text, value):
            fn=ast.parse(text).body[0]
            flow=SparseFlow(classify(fn),fn,dict(rescale=value,w=Parameter("w",(7,16))))
            flow.recognize(fn,16)
            return flow.normalize
        for enabled in (True,False):
            self.assertIs(check_mode(code,enabled),enabled)
            with self.assertRaises(ValueError):
                check_mode(code.replace("sum(dim=-1","sum(dim=0"),enabled)
        with self.assertRaises(ValueError):
            check_mode(code,1)

    def test_rms_dataflow(self):
        for expr in ("torch.square(fp)","fp.square()","fp.pow(2)"):
            self.assertEqual(recognize("RMSNorm",NORM.replace("torch.square(fp)",expr)),"rms")
        self.rejects("RMSNorm", NORM, [
            ("fp = value.to(torch.float)", "fp = value.to(torch.float16)"),
            ("keepdim=True","keepdim=1"), ("mean(-1","mean(0"),
            ("variance_epsilon","different_epsilon"), ("torch.square(fp)","fp.pow(3)"),
            ("    second =", "    surprise()\n    second ="),
            ("    second =", "    unused = fp.square()\n    second ="),
            ("def normalize","@unknown\ndef normalize")])

    def test_rotary_signature(self):
        self.assertEqual(recognize("apply_rotary_pos_emb",ROTATE),"full")
        self.rejects("apply_rotary_pos_emb", ROTATE, [
            ("axis=1","axis=2"), ("axis=1","axis=True"), ("left, right","right, left"),
            ("rotate_half(right)","rotate_half(left)"), ("c.unsqueeze(axis)","s.unsqueeze(axis)")])

    def test_attention_order_and_mask(self):
        self.assertEqual(recognize("eager_attention_forward",ATTENTION),"plain")
        axes = ATTENTION.replace("transpose(2, 3)", "transpose(-2, -1)")
        self.assertEqual(recognize("eager_attention_forward",axes),"plain")
        self.rejects("eager_attention_forward",ATTENTION, [
            ("transpose(2, 3)", "transpose(-6, -1)"),
            ("a, b, v","b, a, v"), (" + bias",""), ("dim=-1","dim=1"),
            ("sim*scaling + bias","(sim+bias)*scaling"), ("weights.matmul(v)","weights.matmul(b)"),
            ("p=dropout","p=scaling"), ("transpose(2, 3)","transpose(1, 3)")])

    def test_attention_bindings(self):
        from types import SimpleNamespace
        from source_reader import Reader, Module
        from check_head_views import FORMS, helper
        cfg = dict(num_attention_heads=6,num_key_value_heads=2)
        def bind(source, selector="attend", suffix=""):
            source += """
class Block:
    def forward(self):
        result = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, """+selector+""")
        """+suffix+"""
        return result
"""
            reader = Reader(source,SimpleNamespace(selective=False,cfg=cfg))
            return reader.method(Module("Block","",{}),"forward",(),{}).args

        expand = helper(FORMS["permuted"]).replace("repeat_kv","spread")
        body = ATTENTION.replace("b.transpose","spread(b,layer.num_key_value_groups).transpose").replace(
            "matmul(v)","matmul(spread(v,layer.num_key_value_groups))")
        source = expand+body
        inline = body.replace("spread(b,layer.num_key_value_groups)",
                              "b.repeat_interleave(layer.num_key_value_groups,dim=-3)").replace(
                              "spread(v,layer.num_key_value_groups)",
                              "torch.repeat_interleave(v,layer.num_key_value_groups,dim=1)")
        self.assertEqual(bind(source),("grouped",))
        self.assertEqual(bind(inline),("grouped",))
        self.assertEqual(bind(source.replace("spread","replicas").replace("attend","scores"),"scores"),
                         ("grouped",))
        for bad in (source+expand,source+body,source+"\nspread=other",source+"\nattend=other",
                    source+"\nif condition:\n    from elsewhere import spread",
                    source+"\nif condition:\n    def attend(): pass",
                    body, source.replace("spread(v,","spread(b,"), inline.replace("dim=-3","dim=2"),
                    inline.replace("v,layer.num_key_value_groups","v,2"),
                    source.replace("def spread","@unknown\ndef spread"),
                    source.replace("    sim =", "    spread = b\n    sim ="),
                    source.replace("transpose(1,2).flatten","transpose(0,2).flatten"),
                    source.replace(" + bias",""),ATTENTION):
            with self.subTest(code=bad[-80:]), self.assertRaises(ValueError):
                bind(bad)
        for selector in ("obj.attend","choose()","unknown","self"):
            with self.assertRaises(ValueError):
                bind(source,selector)
        with self.assertRaisesRegex(ValueError,"ambiguous attention"):
            bind(source,suffix="attend = 0")

    def test_group_expansion(self):
        code = """
def repeat(buffer, copies):
    n,h,t,d = buffer.shape
    broad = buffer[:, :, None, :, :].expand(n,h,copies,t,d)
    return broad.reshape(n,h*copies,t,d)
"""
        self.assertEqual(recognize("repeat_kv",code),"grouped")
        self.rejects("repeat_kv",code,[("n,h,copies,t,d","n,copies,h,t,d"),
                                      ("h*copies","h"),("None","0")])

    def test_grouped_view_indices(self):
        from check_head_views import FORMS, helper, survey
        self.assertEqual(survey(),dict(cases=1200,accepted=10,equal_extent_wrong=1190))
        for name in ("inferred","permuted","interleave"):
            self.assertEqual(recognize("repeat_kv",helper(FORMS[name])),"grouped")
        for name in ("cycling","wrong_dim","misplaced"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError,"unreviewed"):
                recognize("repeat_kv",helper(FORMS[name]))
        for expr in ("x.repeat_interleave(r,-3)", "x.repeat_interleave(dim=1,repeats=r)",
                     "torch.repeat_interleave(x,r,dim=1)"):
            self.assertEqual(recognize("repeat_kv",helper("    return "+expr)),"grouped")

    def test_head_view_rejections(self):
        from check_head_views import FORMS, helper
        self.rejects("repeat_kv",helper(FORMS["inferred"]),[
            ("b,-1,t,d","b,-1,t,-1"),("b,-1,t,d","b,h,t,d"),
            ("b,-1,t,d","b,h*r,d,t"),("b,-1,t,d","b,r*r,t,d"),
            ("b,-1,t,d","b,h*r,t,1"),("-1,h,r","-1,t,r"),
            ("unsqueeze(-3)","unsqueeze(5)"),("r == 1","r == 2"),
            ("return x\n", "return x.transpose(1,2)\n")])
        self.rejects("repeat_kv",helper(FORMS["permuted"]),[
            ("transpose(1,2).",""),("flatten(1,2)","flatten(0,1)"),
            ("flatten(1,2)","flatten(1,3)"),("flatten(1,2)","flatten(2,1)")])
        self.rejects("repeat_kv",helper(FORMS["interleave"]),[
            ("dim=1, ",""),("dim=1","dim=True"),("dim=1","dim=4"),
            ("repeats=r","repeats=2"),("repeats=r","repeats=r,output_size=4"),
            ("x, dim=1","x, r, dim=1"),("x, dim=1","x.transpose(1,2), dim=1")])

    def test_rotate_sign(self):
        code = """
def flip(t):
    half = t.shape[-1] // 2
    return torch.cat([-t[...,half:],t[...,:half]],dim=-1)
"""
        self.assertEqual(recognize("rotate_half",code),"half")
        self.rejects("rotate_half",code,[("-t[","t["),("// 2","// 4")])

    def test_rotary_outer_product(self):
        code = """
@torch.no_grad()
@dynamic_rope_update
def phase(layer,x,position_ids):
    rates=layer.inv_freq[None,:,None].float().expand(position_ids.shape[0],-1,1).to(x.device)
    pos=position_ids[:,None,:].float()
    device=x.device.type if isinstance(x.device.type,str) and x.device.type != 'mps' else 'cpu'
    with maybe_autocast(device_type=device, enabled=False):
        ticks=(rates.float() @ pos.float()).transpose(1,2)
        angles=torch.cat((ticks,ticks),dim=-1)
        c=angles.cos()*layer.attention_scaling
        s=angles.sin()*layer.attention_scaling
    return c.to(dtype=x.dtype),s.to(dtype=x.dtype)
"""
        self.assertEqual(recognize("RotaryEmbedding",code),"rotary")
        self.rejects("RotaryEmbedding",code,[
            ("enabled=False","enabled=True"),("enabled=False","enabled=0"),
            ("'mps'","'cpu'"), ("transpose(1,2)","transpose(0,2)"),
            ("[:,None,:]","[:,:,None]"), ("sin()*layer.attention_scaling","sin()"),
            ("torch.no_grad()", "unknown()"), ("rates.float()", "change(rates)")])
        decorated = "@use_kernel_func_from_hub('rotary_pos_emb')" + ROTATE
        self.assertEqual(recognize("apply_rotary_pos_emb",decorated),"full")
        self.rejects("apply_rotary_pos_emb",decorated,[("rotary_pos_emb","unknown")])

    def test_phase_permutations(self):
        from check_axis_products import survey
        result = survey()
        self.assertEqual(result["outcomes"], {
            "distinct_equivalent": 14, "distinct_incompatible": 744, "distinct_wrong_shape": 106,
            "equal_equivalent": 28, "equal_incompatible": 192, "equal_wrong_shape": 336,
            "equal_wrong_values": 308,
        })
        self.assertEqual(result["cases"],864)
        self.assertEqual(result["accepted"],dict(matmul=2,multiply=12))

    def test_phase_axis_guards(self):
        from check_axis_products import fixture
        code = fixture("p.transpose(1,2) @ f.transpose(-2,-1)")
        self.assertEqual(recognize("RotaryEmbedding",code),"rotary")
        # Both forms produce the same source indices. Prove each half independently.
        mixed = code.replace("(ticks,ticks)", "(ticks,(f @ p).transpose(1,2))")
        self.assertEqual(recognize("RotaryEmbedding",mixed),"rotary")
        self.rejects("RotaryEmbedding",code,[
            ("p.transpose(1,2)", "p.transpose(0,2)"),
            ("p.transpose(1,2)", "p.permute(0,0,1)"),
            ("p.transpose(1,2)", "p.permute(-4,-1,-2)"),
            ("p.transpose(1,2)", "p.permute(0,True,2)"),
            ("p.transpose(1,2)", "p.transpose(1,2).expand(-1,-1,obj.inv_freq.shape[0])"),
            ("shape[0]", "shape[1]"), ("shape[0]","shape[True]"),
            ("shape[0]", "shape[3]"), ("-1,1).to", "1,1).to"),
            ("[:,None,:]", "[:,None,::-1]"), ("[:,None,:]", "[...,None,...]"),
            ("[:,None,:].float()", "[:,None,:]"),
            (".to(x.device)", ".to(x.dtype)"), (".to(x.device)", ""),
            ("(ticks,ticks)", "(ticks,ticks.transpose(0,1))"),
            ("(ticks,ticks)", "(ticks,ticks*f)"),
            ("(ticks,ticks)", "(ticks,1)"), ("(ticks,ticks)", "(ticks,)"),
            ("(ticks,ticks)", "(ticks,ticks,ticks)")])
        reduction = fixture("(p.transpose(1,2).expand(-1,-1,obj.inv_freq.shape[0]) @ f)"
                            ".expand(-1,-1,obj.inv_freq.shape[0])")
        with self.assertRaisesRegex(ValueError,"non-singleton contraction"):
            recognize("RotaryEmbedding",reduction)

    def test_phase_view_and_work_bounds(self):
        from check_axis_products import fixture
        code = fixture("p.transpose(-2,-1) * f.transpose(1,2)").replace(
            "position_ids[:,None,:].float()", "position_ids.to(torch.float32).unsqueeze(-2)")
        self.assertEqual(recognize("RotaryEmbedding",code),"rotary")
        self.rejects("RotaryEmbedding",code,[
            ("unsqueeze(-2)", "unsqueeze(-4)"),
            ("to(torch.float32)", "to(torch.float32,device=x.device)"),
            ("to(torch.float32)", "to(dtype=x.dtype)"),
            ("to(torch.float32)", "float(memory_format=1)"),
            (" * f", " + f"),(" * f", " * p * f")])
        views = code.replace("p.transpose", "p"+".transpose(1,1)"*130+".transpose")
        with self.assertRaisesRegex(ValueError,"work limit"):
            recognize("RotaryEmbedding",views)

    def test_frequency_order(self):
        code = """
def phase(layer, x, position_ids):
    grid = position_ids[...,None].float()
    rates = layer.inv_freq.to(dtype=torch.float32,device=x.device)
    a = rates
    ticks = grid * a
    phase = torch.cat([ticks,ticks],dim=-1)
    c = torch.cos(phase) * layer.attention_scaling
    s = torch.sin(phase) * layer.attention_scaling
    return c.to(dtype=x.dtype), s.to(dtype=x.dtype)
"""
        self.assertEqual(recognize("RotaryEmbedding",code),"rotary")
        self.rejects("RotaryEmbedding",code,[("torch.sin","torch.cos"),("grid * a","grid + a")])


if __name__=="__main__":
    unittest.main()
