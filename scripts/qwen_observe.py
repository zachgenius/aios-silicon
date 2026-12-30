"""Review a clean E23/E24 trace and calculate E26 logical BF16 traffic."""
import csv
from math import ceil, isfinite
from pathlib import Path
from statistics import median
import sys

from qwen import check, SHA
from qwen_auto import TASKS, verify_outputs

# Four BF16 projections per layer, plus one tied vocabulary matrix per selection.
TRUNK = 2 * 28 * (4096*1024 + 1024*2048 + 6144*1024 + 1024*3072)
HEAD = 2 * 151936 * 1024


def logical_gbps(steps, count, command_ms):
    return (steps*TRUNK + count*HEAD)/(command_ms*1e6)


def inspect(path):
    lines = Path(path).read_text().splitlines()
    check("Clean working tree" in lines and lines[-1:] == ["Suite exit=0"], "dirty or incomplete")
    check(any("strict_archive_hits=8" in s and SHA in s for s in lines)
          and any(s.startswith(("E22 indirect_archive_hits=9 trunk=254 whole=259 ",
                                "E22 indirect_archive_hits=10 trunk=254 whole=259 gate=fixed "))
                  for s in lines), "wrong image or archive")
    return lines


def rows(lines, name):
    return list(csv.DictReader(s for s in lines if s.startswith(name + ",")))


def reference():
    trace = Path(__file__).resolve().parents[1] / "results/2026-12-22-qwen-auto.txt"
    return verify_outputs(inspect(trace))


def percentiles(values):
    ordered = sorted(values)
    return [median(ordered), *(ordered[ceil(p*len(ordered))-1] for p in (.95, .99, 1))]


def value(v):
    return None if v == "NA" else int(v)


def show(seq):
    xs = [v for v in seq if v is not None]
    return f"{median(xs):.2f}" if xs else "NA"


def sensors(lines):
    hz = next(([int(v) for v in s.split(",")[1:]] for s in lines if s.startswith("hz_by_index,")), [])
    samples = rows(lines, "sensor")
    phases = [s["phase"] for s in samples]
    check(len(samples)>10 and phases == ["before"]*5 + ["run"]*(len(samples)-10) + ["after"]*5,
          "incomplete sensor phases")
    run = []
    for phase in ("before", "run", "after"):
        group = [s for s in samples if s["phase"] == phase]
        last = 0
        for s in group:
            end, span = float(s["end_s"]), float(s["span_s"])
            check(0 < span <= end and abs(end-last-span) < .1 and int(s["thermal"]) in range(3),
                  "invalid window")
            last = end
            util, energy = value(s["device_pct"]), value(s["gpu_nJ"])
            check((util is None or 0<=util<=100) and (energy is None or energy>=0), "bad counters")
            s["util"], s["watts"] = util, None if energy is None else energy/1e9/span
            raw = s["GPUPH_24Mticks_OFF_P1_to_P15"]
            s["mhz"] = s["active"] = None
            if raw != "NA":
                ticks = list(map(int, raw.split()))
                check(len(ticks)==16 and min(ticks)>=0 and sum(ticks)>0, "bad P-states")
                active = sum(ticks[1:])
                s["active"] = 100*active/sum(ticks)
                if active and hz and hz[0]==0 and not any(ticks[len(hz):]):
                    s["mhz"] = sum(t*h for t,h in zip(ticks,hz))/active/1e6
            if phase == "run":
                run.append((end-span, end, s))
        if all(s["watts"] is not None for s in group):
            print(phase, "interval mean GPU W",
                  round(sum(int(s["gpu_nJ"]) for s in group)/1e9/sum(float(s["span_s"]) for s in group),3))
        print(phase, len(group), "windows, thermal", sorted(set(s["thermal"] for s in group)),
              "low_power", sorted(set(s["low_power"] for s in group)),
              "MHz available", sum(s["mhz"] is not None for s in group),
              *(f"{k}={show(s[k] for s in group)}" for k in ("util","active","mhz","watts")))
    return run


def review(lines):
    expected = reference()
    refs = [s.split(",") for s in lines if s.startswith("reference,")]
    check([r[1] for r in refs]==["long","early"], "missing direct control")
    for _, name, prompt, cap, count, stop, *ids in refs:
        check(tuple(map(int,(prompt,cap,count)))==TASKS[name] and list(map(int,ids))==expected[name]
              and stop==("eos" if name=="early" else "length"), "reference mismatch")
    windows = sensors(lines)
    req = rows(lines,"request")
    last = 0
    for i,r in enumerate(req):
        name = ("long","early")[i%2]
        prompt, _, count = TASKS[name]
        steps = prompt+count-1
        check(r["case"]==name and tuple(int(r[k]) for k in ("steps","ids","commits","waits"))
              ==(steps,count,1,1), "work drift")
        t, wall, gpu = (float(r[k]) for k in ("start_s","wall_ms","command_ms"))
        check(last-.000002<=t<300 and isfinite(wall) and 0<gpu<=wall+.01, "bad timing")
        last = t+wall/1000
        r.update(t=t, wall=wall, gpu=gpu, gb=logical_gbps(steps,count,gpu))
        r["window"] = max(windows, key=lambda w: min(w[1],last)-max(w[0],t))[2]
    check(last>=299.9 and windows[-1][1]>=last-.01
          and any(s.startswith(f"E24 verified={len(req)} elapsed_s=") and float(s.split("=")[-1])>=300
                  for s in lines), "incomplete test")
    print("requests", len(req), "elapsed", round(last,3), "logical bytes per forward/head", TRUNK, HEAD)
    for name in ("long","early"):
        group = [r for r in req if r["case"]==name]
        print(name, "median wall minus command ms", show(r["wall"]-r["gpu"] for r in group),
              "median output IDs/s including prompt", show(1000*TASKS[name][2]/r["wall"] for r in group))
        for key in ("wall","gpu","gb"):
            print(name, len(group), key, "p50/95/99/max",
                  *(round(v,3) for v in percentiles([r[key] for r in group])))
        print(name, "minute wall medians", *(show(r["wall"] for r in group if int(r["t"]//60)==m)
                                             for m in range(5)))
        cutoff = 2*median(r["wall"] for r in group)
        for spike in (False, True):
            subset = [r for r in group if (r["wall"]>cutoff)==spike]
            print(name, "spikes" if spike else "others", len(subset),
                  *(f"{k}={show(r['window'][k] for r in subset)}" for k in ("util","active","mhz","watts")))
        worst = max(group, key=lambda r:r["wall"])
        print("worst", name, worst["t"], worst["wall"], worst["gpu"], worst["window"])


if __name__=="__main__":
    review(inspect(sys.argv[1]))
