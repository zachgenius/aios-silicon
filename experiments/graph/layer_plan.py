"""E322. Derive legal inter-tile barriers from the compiled prompt and slot lifetimes."""
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
from statistics import mean
from continuation import digest, check
from continuation_review import native, fixtures, ROOT
from wide_check import image
from wide_review import read, show

FILES = {
    "manifest.json":"7b3c3de6ee6ae7c22fcbf08cb0f9bbbffe9ecefb113a41794f545c478debd7fe",
    "prefill-memory.json":"151ad0f2250004289833c32043e38c62170a17330bf718524f8e415218bcf6a5",
    "binding.inc":"e0def78dc3e398c8383d47bc6525a32a4bf4376ca0eca70240283633bc8f6b26",
    "prefill.inc":"afc4bbc89edd890643a67b0908ee492edda352ef6080714a865bb31fdb6d26e6",
    "graph.inc":"6fbe5fc72b64cc493b2e8651ce5b2e5c14856de397358da98272a795c55ba272",
    "short.inc":"4f2c9b2cf5c02efd7dc080b3edc1867edab6a9053d6619d76bd431196d162d98",
}


def baseline():
    check(digest(ROOT.read_bytes())=="b5bcd12b7d7dde2a39640a0a6a5f250455ae98607bf41c2cc7e0b8e3de40f17b","E319")
    _,_,clock = native(read(ROOT),fixtures())
    first,feedback,wall = map(mean,zip(*(clock[("control",32),j] for j in range(6))))
    target = wall/2-feedback
    show("E319 first feedback wall ms",first,feedback,wall,"remaining at 2x",target)
    return feedback,wall,target


def screen():
    from cost_review import panel
    path = Path("results/2026-12-25-e311-time.txt")
    check(digest(path.read_bytes())=="cf3efdf0d05f877842fdb9bf720669b7fed51067aeab7b4052565033203269dd","E311")
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        panel(path,8)
    feedback,wall,target = baseline()
    for mode in ("am","lm"):
        times = [(float(p[7]),float(p[9])) for p in read(path)
                 if p[0]=="profile" and p[2]==mode and p[3]=="0" and int(p[1])>=0]
        check(len(times)==8,"E311 coverage")
        a,b = map(mean,zip(*times))
        show("E311",mode,"projections attention",a,b,"minima",*map(min,zip(*times)),
             "factor needed with all else free",(a+b)/target)
        show("E319 estimated ratio if both halved and rest free",wall/(feedback+(a+b)/2))


def load_plan():
    root,meta = image("wide")
    for name,sha in FILES.items():
        check(digest((root/name).read_bytes())==sha,name)
    return root,meta,json.loads((root/"prefill-memory.json").read_text())


def partitions(ops,slots):
    # A cut occurs before an instruction, never inside grouped attention.
    # The fused attention instruction consumes positions and masks implicitly.
    marks = [i for kind,i,*_ in ops if kind=="Attention"]
    check(marks and [i for _,i,*_ in ops]==sorted({i for _,i,*_ in ops}),"call order")
    active = [s for s in slots if "first" in s and s["first"]>=0]
    def carry(i):
        return sum(s["bytes"] for s in active if s["first"]<i<=s["last"])
    cuts = []
    for a,b in zip(marks,marks[1:]):
        # Prefer the latest equally cheap cut (after the residual).
        choices = [i for _,i,*_ in ops if a<i<=b]
        cuts.append(min(choices,key=lambda i:(carry(i),-i)))
    return cuts, [carry(i) for i in cuts]


def schedule(ops,parts,cuts,order):
    check(parts>0 and order in ("tile","layer","product"),"order")
    last = max(i for op,i,*_ in ops if op=="Attention")
    # A final append still runs on all tiles, even when attention is dead.
    jobs = [(t,i) for t in range(parts) for _,i,*_ in ops if t==parts-1 or i<=last]
    if order=="layer":
        jobs.sort(key=lambda job:(bisect_right(cuts,job[1]),job[0]))
    if order=="product":
        jobs.sort(key=lambda job:job[1])
    return jobs


def validate(ops,parts,jobs):
    expected = schedule(ops,parts,[],"tile")
    check(Counter(jobs)==Counter(expected),"job coverage")
    # Every original dependency inside a tile and the cache append order
    # across tiles are preserved. Cache calls append before reading.
    for t in range(parts):
        check([i for j,i in jobs if j==t]==[i for j,i in expected if j==t],"local order")
    for kind,i,*_ in ops:
        if kind=="Attention":
            check([t for t,j in jobs if j==i]==list(range(parts)),"causal order")


def describe(meta,memory,n,report=False):
    b = meta["binding"]
    width = b["tile"]
    check(width<=n<=32768 and n%width==0 and n+31<=b["capacity"],"whole tiles and continuation")
    parts = n//width
    ops = b["prompt"]
    cuts,live = partitions(ops,memory["slots"])
    products = {p["call"]:p for p in meta["prefill"]["dense"]}
    groups = {i for op,i,*_ in ops if op=="Attention"}
    check(len(products)==len(meta["prefill"]["dense"]) and
          all(p["storage"]=="bf16" and p["rows"]==width and not p["bias"] for p in products.values()),"dense")
    last = max(groups)
    variants = {}
    for order in ("tile","layer","product"):
        jobs = schedule(ops,parts,cuts,order)
        validate(ops,parts,jobs)
        variants[order] = [(t,i) for t,i in jobs if i in products or
                           (i in groups and (i!=last or t==parts-1))]
        check(Counter(variants[order])==Counter(variants["tile"]),"work drift")
    if report:
        calls = variants["tile"]
        weight = lambda i:2*products[i]["k"]*products[i]["cols"]
        repeated = sum(weight(i) for _,i in calls if i in products)
        unique = sum(map(weight,products))
        att = [t for t,i in calls if i in groups]
        edges = sum(width*width*t+width*(width+1)//2 for t in att)
        print("graph tiles layers cuts",parts,len(groups),cuts)
        print("projection calls FLOP logical BF16 bytes once per call vs once per matrix",
              len(calls)-len(att),repeated*width,repeated,unique)
        print("append pairs",parts*len(groups),"attention groups",len(att),
              "causal pairs per head across layers",edges,"QK plus PV FLOP",4*edges*b["heads"]*b["dim"])
        # An explicit save/restore schedule. Include persistent rotary features
        # at each cut. Rebinding them in place would avoid repeated copies.
        print("layer cuts per-tile live bytes",sorted(Counter(live).items()),
              "extra pool bytes",parts*max(live,default=0),"explicit save+restore bytes",2*parts*sum(live))
        print("KV reserved bytes",(n+31)*b["states"]*b["kv"]*b["dim"]*4,
              "original mutable bytes",memory["mutable_bytes"])
    return variants


def recapture(meta,memory):
    from test_binding import inputs
    from binding import capture,analyze
    from indexed import lower
    from optimize import fuse
    from memory import lifetimes
    from state import transition
    b = meta["binding"]
    width = b["tile"]
    source,task = next((s,t) for key,s,t,_ in inputs() if key=="decoder")
    _,raw,limit = capture(source,task,width)
    got = analyze(raw,width,source,memory)
    check(limit>=b["capacity"] and [list(x) for x in got["ops"]]==b["prompt"] and
          got["geometry"]==tuple(b[k] for k in ("heads","kv","dim","states")),"binding drift")
    g = lower(fuse(raw),window=True)
    pairs = transition(g,width,width,window=True)
    persistent = set(pairs)|set(pairs.values())
    for k,interval in lifetimes(g).items():
        slot = memory["slots"][k]
        if k in persistent:
            check(slot["persistent"],"state")
        else:
            check((slot["first"],slot["last"])==interval and slot["bytes"]==g.values[k].size,"carry drift")
    for p in meta["prefill"]["dense"]:
        op,args,out,_ = g.calls[p["call"]]
        check(op=="linear" and args[1].shape==(p["cols"],p["k"]) and args[1].slot in g.constants
              and out.count==width*p["cols"],"projection drift")
    print("recaptured capacities",limit,b["capacity"],"lifetime slots",len(g.values))


if __name__=="__main__":
    root,meta,memory = load_plan()
    recapture(meta,memory)
    describe(meta,memory,4096,True)
    screen()
    print("PASS recaptured lifetimes, ordered tile dependencies and E311/E319 screen")
