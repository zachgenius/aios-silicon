"""E242. Sample the unmodified archived Metal pipelines inside a real prefill."""
from contextlib import ExitStack
from statistics import median
import sys
import time
import json

from grouped import (Path, require, compile_host, link, digest, folder, ENV, subprocess,
                     np, record, prompt, snapshot, tempfile, invoke)
from tiles import read, unpack

HERE = Path(__file__).resolve().parent
N = 4096
K = 32


def tagged(program):
    # Mark every full-tile dispatch group. Infer repeated layer boundaries from
    # the validated seven-product schedule, keeping the early return in place.
    prefix, rest = program.split("void tile(bool select){\n")
    body, suffix = rest.split("\n}\nvoid mini(")
    result = []
    products = attention = pairs = 0
    head = False
    for line in body.splitlines():
        s = line.strip()
        if s == "if(!select)return;":
            require(products == 192 and attention == 27 and pairs == 28, "early cut")
            result.append(line)
            continue
        if s.startswith("product<"):
            phase = "P"
            products += 1
        elif s.startswith("attend<true>"):
            phase = "A"
            require(pairs == attention+1 and products == 7*attention+3, "sequence")
            attention += 1
        elif s.startswith("pair("):
            phase = "R"
            pairs += 1
        elif s.startswith("tail("):
            head = True
            phase = "H"
        else:
            require(s.startswith(("ordinary<", "choose(")), "unrecognized operation")
            phase = "H" if head else "R"
        layer = 28 if head else max(0, products-1)//7
        result.append(f"    w.meter.enter(e,w.error,'{phase}',{layer});")
        result.append(line)
    require((products, attention, pairs, head) == (196, 28, 28, True), "phase coverage")
    return prefix+"void tile(bool select){\n"+"\n".join(result)+"\n}\nvoid mini("+suffix


def build(base, root):
    meta = json.loads((HERE/"layout_hashes.json").read_text())
    for name, target in meta["hashes"].items():
        if name.endswith(".hpp"):
            continue
        require(digest((base/name).read_bytes()) == target, "E240 drift "+name)
    link(root, base)
    (root/"groups.json").hardlink_to(base/"groups.json")
    (root/"straight.inc").write_text(tagged((base/"straight.inc").read_text()))
    compile_host(root, ["-DAIOS_JOIN_KV", "-DAIOS_GROUPED", "-DAIOS_LONG_SCHEDULE", "-DAIOS_TILE_METER"])


def cases(base, root, modes):
    ids = [prompt(512), prompt(N), prompt(512)]
    gold = invoke(base, ids, k=4)
    require(gold[0].tobytes() == gold[-1].tobytes(), "reference isolation")
    print("score gate", digest(gold.tobytes()))
    for mode in modes:
        p = subprocess.run([root/"window", "scores"], input=b"".join(record(x, 4) for x in ids),
                           capture_output=True, env=dict(ENV, AIOS_METER=mode, AIOS_TAIL="auto"), timeout=90)
        require(p.returncode == 0, p.stderr.decode()[-700:])
        require(p.stdout == gold.tobytes(), "full score drift")
        print("bitwise scores", mode, 12)


def measure(base, root, modes, rounds, ids, offset=0):
    names = ["base", *modes]
    payload = record(ids, K)
    print("fixture", len(ids), K, digest(payload), "rounds", rounds, "offset", offset)
    times = {}
    greedy = None
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp, ExitStack() as stack:
        workers = {}
        for name in names:
            f = stack.enter_context((Path(tmp)/name).open("wb"))
            exe = (base if name == "base" else root)/"window"
            workers[name] = stack.enter_context(subprocess.Popen(
                [exe, "generate"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=f,
                env=dict(ENV, AIOS_METER=name, AIOS_TAIL="auto")))
        try:
            for j in range(-1, rounds):
                # Rotate then reverse consecutive sets to balance relative order.
                order = names[:]
                if j >= 0:
                    shift = (j//2+offset) % len(names)
                    order = names[shift:]+names[:shift]
                    if (j+offset)%2:
                        order.reverse()
                for name in order:
                    time.sleep(.24)
                    start = time.monotonic()
                    line = read(workers[name], payload)
                    wall = (time.monotonic()-start)*1000
                    out, (submits, first, total, gpu, all_gpu) = unpack(line, ids, K)
                    if greedy is None:
                        greedy = out
                        print("history", digest(np.asarray(out,"<u4").tobytes()))
                    require(greedy == out and submits == len(ids)//256+1, "IDs or submissions")
                    require(0 < gpu <= first < total <= wall+.2 and gpu < all_gpu, "timing")
                    if j >= 0:
                        times[j, name] = (first, gpu, total-first, wall)
                        print("request", j, name, *np.round(times[j, name], 5))
        finally:
            for p in workers.values():
                p.stdin.close()
            for name, p in workers.items():
                if p.wait(timeout=45):
                    print((Path(tmp)/name).read_text()[-600:])
                    raise RuntimeError("worker "+name)
        profiles = {}
        for name in names:
            logs = (Path(tmp)/name).read_text().splitlines()
            enc = [float(s.split()[1]) for s in logs if s.startswith("encoding ")]
            require(len(enc) == rounds+1, "encode clock")
            a = np.array([times[i,name] for i in range(rounds)])
            b = np.array([times[i,"base"] for i in range(rounds)])
            print("summary", name, "first GPU decode wall", *np.median(a, axis=0).round(4),
                  "paired ratios", *np.median(a/b,axis=0).round(4), "encode", round(median(enc[1:]),4))
            if name == "base":
                continue
            for s in logs:
                if s.startswith("calibration "):
                    print(name, s)
            tiles = np.array([list(map(float,s.split()[1:])) for s in logs if s.startswith("tile ")])
            tiles = tiles.reshape(rounds+1, len(ids)//256, 15)[1:]
            require(np.isfinite(tiles).all() and (tiles[:,:,0] == np.arange(1, rounds+1)[:,None]).all()
                    and (tiles[:,:,1] == (np.arange(rounds)%7)[:,None]).all()
                    and (tiles[:,:,2] == np.arange(len(ids)//256)).all(), "tile index")
            require(np.max(abs(tiles[:,:,4].sum(axis=1)-a[:,1])) < .001, "command totals")
            require(np.max(abs(tiles[:,:,7:].sum(axis=2)-tiles[:,:,6])) < .001, "pass totals")
            profiles[name] = tiles
            for i,t in enumerate(tiles):
                print("regions", name, i, *t[:,3:].sum(axis=0).round(5))
            print("per tile medians", name, "index passes GPU span covered P A R H U B K M")
            for tile in np.median(tiles, axis=0):
                print("tile", name, int(tile[2]), *tile[3:].round(5))
            print("median sums", name, *np.median(tiles[:,:,3:].sum(axis=1),axis=0).round(5))
    return times, profiles


def compare(times, profiles):
    # Each measured request isolates four contiguous layers. Sum each layer
    # exactly once, with an independent intact band covering the same work.
    whole = profiles["block"][:,:,12]
    reference = median(times[j,"base"][1] for j in range(7))
    require(whole.shape == (7,16) and whole.min()>0, "intact bands")
    print("budget sum intact", round(whole.sum(),4), "baseline", round(reference,4))
    for name in ("band", "detail"):
        if name not in profiles:
            continue
        t = profiles[name]
        products = t[:,:,7]+t[:,:,13]
        attention = t[:,:,8]+t[:,:,14]
        active = products+attention+t[:,:,9]
        require(np.min(products)>0 and np.min(attention)>0 and np.min(t[:,:,9])>0, "missing phase")
        require((t[:,:-1,10]==0).all() and (t[:,-1,10]>0).all(), "head only once")
        if name == "detail":
            require(t[:,:,13:].min()>0, "missing pack or merge")
        else:
            require(t[:,:,13:].max()==0, "unexpected splits")
        ratio = np.array([times[j,name][1]/times[j,"base"][1] for j in range(7)])
        local = active.sum(axis=1)/whole.sum(axis=1)
        head = median(t[:,-1,10])
        print(name, "paired GPU ratios", *ratio.round(4), "local pass/intact ratios", *local.round(4))
        print(name, "summed over bands. tile projection attention other head intact pack merge ms")
        for j in range(16):
            print("bandtile", name, j, *np.round([products[:,j].sum(), attention[:,j].sum(),
                t[:,j,9].sum(), median(t[:,j,10]), whole[:,j].sum(), t[:,j,13].sum(), t[:,j,14].sum()],5))
        print("sweep", name, "projection attention other head pack merge", *np.round(
              [products.sum(), attention.sum(), t[:,:,9].sum(), head, t[:,:,13].sum(), t[:,:,14].sum()],4))
        print("check", name, "GPU local pooled_local", *np.round(
              [median(ratio), median(local), active.sum()/whole.sum()],5),
              "baseline minus measured phases ms", round(reference-active.sum()-head,4))
        passed = all(abs(x-1)<=.05 for x in (median(ratio), median(local), active.sum()/whole.sum()))
        print("attribution", name, "eligible" if passed else "perturbed")
    print("attention only median ms", round(median(profiles["attention"][:,:,8].sum(axis=1)),4))


def main(stage):
    base = folder("long-candidate")
    snapshot()
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        root = Path(tmp).resolve()
        build(base, root)
        if stage == "meter_screen":
            modes = ["whole", "all", "attention"]
            cases(base, root, modes)
            measure(base, root, modes, 2, prompt(N))
        elif stage == "meter_bands":
            modes = ["block", "band", "detail", "attention"]
            cases(base, root, modes)
            times, profiles = measure(base, root, modes, 7, prompt(N))
            compare(times, profiles)
        else:
            raise ValueError(stage)
    snapshot()
    print("PASS real prefill controls")


if __name__ == "__main__":
    main(sys.argv[1])
