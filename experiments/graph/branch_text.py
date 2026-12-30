"""Print nonterminal GPU-selected alternatives and their greedy suffixes."""
import argparse
from pathlib import Path
import json
from tokenizers import Tokenizer
from fork_client import OFF,VOCAB,ROOT,ask,process,check
from rank_check import cases,pins


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--branches",type=int,default=4)
    parser.add_argument("--tokens",type=int,default=5,help="additional tokens after each selected ID")
    model=Path(__file__).resolve().parents[2]/"models/qwen35"
    parser.add_argument("--tokenizer",type=Path,default=model/"tokenizer.json")
    parser.add_argument("--eos",type=int,default=248044)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--shared",dest="mode",action="store_const",const="shared",
                       help="E399 grouped rows with shared projection reads")
    group.add_argument("--separate",dest="mode",action="store_const",const="separate",
                       help="E399 grouped rows with independent projection reads")
    group.add_argument("--depth",dest="mode",action="store_const",const="depth",
                       help="E400 grouped generation with four or eight nonterminal roots")
    group.add_argument("--lean",dest="mode",action="store_const",const="lean",
                       help="E401 single-bank generation for four or eight roots")
    group.add_argument("--halt",dest="mode",action="store_const",const="halt",
                       help="E402 stop issuing levels when every branch has finished")
    group.add_argument("--matrix",dest="mode",action="store_const",const="branch_mm",
                       help="E404 SIMD matrix projections with reassociated arithmetic")
    group.add_argument("--register",dest="mode",action="store_const",const="branch_reg",
                       help="E404 register sharing with the original reduction order")
    group.add_argument("--by-width",dest="mode",action="store_const",const="branch_width",
                       help="E405 register sharing for 4, reassociated matrix products for 8")
    group.add_argument("--parallel-pick",dest="mode",action="store_const",const="branch_pick",
                       help="E406 by-width projections with parallel greedy selection")
    group.add_argument("--packed-panels",dest="mode",action="store_const",const="panel",
                       help="E408 packed BF16 feedback for eight branches, adds 995 MB of weights")
    group.add_argument("--one-copy",dest="mode",action="store_const",const="one",
                       help="E409 one weight file per worker, packed at eight and row-major at four")
    a=parser.parse_args()
    if a.mode=="one" and a.branches==4:
        a.mode="branch_pick"
    if a.mode=="panel" and a.branches!=8:
        parser.error("--packed-panels requires --branches 8")
    grouped=a.mode in ("depth","lean","halt","branch_mm","branch_reg","branch_width","branch_pick","panel","one")
    if grouped and a.branches not in (4,8):
        parser.error("grouped generation requires --branches 4 or 8")
    if a.mode in ("shared","separate") and (a.branches,a.tokens)!=(8,1):
        parser.error("E399 requires --branches 8 --tokens 1")
    tokenizer=Tokenizer.from_file(str(a.tokenizer))
    ids=tokenizer.encode(a.prompt,add_special_tokens=False).ids
    if not ids or not 1<=a.branches<=8 or a.tokens<1 or len(ids)+a.branches*a.tokens>64:
        parser.error(f"need a nonempty prompt, 1..8 branches, positive tokens and "
                     f"{len(ids)} prompt IDs + branches * tokens <= 64")
    if (a.eos!=OFF and not 0<=a.eos<VOCAB) or max(ids)>=VOCAB:
        parser.error("IDs must fit the image vocabulary or use 4294967295 to disable EOS")
    if a.mode=="one":
        from one_check import LIVE,STAMP,pins as one_pins
        check(json.loads(STAMP.read_text())["files"]==one_pins(),"revalidate one-copy worker")
        return generate(a,ids,tokenizer,LIVE)
    cases()
    check(pins()==json.loads((ROOT/"rank_verified.json").read_text()),"revalidate image")
    if a.mode:
        from sibling_check import hashes
        proof=json.loads((ROOT/"sibling_verified.json").read_text())
        check(hashes()==proof["hashes"],"revalidate grouped workers")
    if grouped:
        from depth_check import pins as depth_pins
        check(depth_pins()==json.loads((ROOT/"depth_verified.json").read_text())["pins"],
              "revalidate depth workers")
    if a.mode in ("branch_mm","branch_reg","branch_width","branch_pick","panel"):
        proof=json.loads((ROOT/"branch_matrix_verified.json").read_text())
        from fork_client import digest
        check(all(digest(ROOT/name)==h for name,h in proof["proof"].items()),
              "revalidate matrix workers")
    if a.mode in ("branch_width","branch_pick","panel"):
        bound=json.loads((ROOT/"branch_width_verified.json").read_text())
        check(bound["base"]==digest(ROOT/"branch_matrix_verified.json") and
              all(digest(ROOT/name)==h for name,h in bound["workers"].items()),
              "revalidate width worker")
    if a.mode in ("branch_pick","panel"):
        pick=json.loads((ROOT/"branch_pick_verified.json").read_text())
        check(pick["base"]==digest(ROOT/"branch_width_verified.json") and
              all(digest(ROOT/name)==h for name,h in pick["workers"].items()),"revalidate selectors")
    if a.mode in ("lean","halt"):
        from lean_check import proof as lean_pins
        check(lean_pins()==json.loads((ROOT/"lean_verified.json").read_text())["pins"],
              "revalidate single-bank workers")
    if a.mode=="halt":
        from halt_check import pins as halt_pins
        check(halt_pins()==json.loads((ROOT/"halt_verified.json").read_text()),
              "revalidate gated workers")
    if a.mode=="panel":
        from panel_check import PROOF,pins as layout_pins
        check(json.loads(PROOF.read_text())["workers"]==layout_pins(),"revalidate packed layout")
    generate(a,ids,tokenizer,(a.mode or "rank")+"_generate")


def generate(a,ids,tokenizer,worker):
    with process(worker) as p:
        output,_,_=ask(p,ids,a.branches,a.tokens,a.eos)
    print("prefix",len(ids),"tokens",repr(a.prompt))
    for root,score,suffix in output:
        text=tokenizer.decode([root,*suffix],skip_special_tokens=False)
        print(f"id={root} logit={score:.5f} text={text!r}")


if __name__=="__main__":
    main()
