"""Generate fixed-width Apple ARM64 BF16 dot products for the compiled graph."""
import json
from pathlib import Path
from graph import require
from lower import lower

dest=Path("build/aot/8b")
g=json.loads((dest/"graph.json").read_bytes())
plan=lower(g)
require(plan==json.loads((dest/"plan.json").read_bytes()),"stale schedule")
widths=sorted({g["tensors"][n["weights"][0]]["shape"][1] for n in g["operations"]
               if n["op"] in ("qkv","residual","head","gate_up")})
require(widths==[4096,12288],"unsupported ARM64 geometry")
text=[".text"]
for n in widths:
    # x0, x1 are the two inputs. v0..v7 and v16..v21 are caller saved.
    text.append(f"""
.p2align 4
.global _aios_dot_{n}
_aios_dot_{n}:
    mov w2, #{n//16}
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
1:
    ldp q16, q17, [x0], #32
    ldp q4, q5, [x1], #32
    shll v18.4s, v16.4h, #16
    shll2 v19.4s, v16.8h, #16
    ldp q6, q7, [x1], #32
    shll v20.4s, v17.4h, #16
    shll2 v21.4s, v17.8h, #16
    fmla v0.4s, v18.4s, v4.4s
    fmla v1.4s, v19.4s, v5.4s
    fmla v2.4s, v20.4s, v6.4s
    fmla v3.4s, v21.4s, v7.4s
    subs w2, w2, #1
    b.ne 1b
    fadd v0.4s, v0.4s, v1.4s
    fadd v2.4s, v2.4s, v3.4s
    fadd v0.4s, v0.4s, v2.4s
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
    ret
""")
(dest/"rows.S").write_text("\n".join(text))
print("ARM64 generated widths",widths,"steps",len(plan["commands"]))
