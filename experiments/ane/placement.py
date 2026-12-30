"""Check a launched query against the Instruments Neural Engine hardware table."""
import hashlib
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(program, toc, hw):
    launches = toc.findall("./run[@number='1']/info/target/process")
    require(len(launches) == 1, "expected one launched target")
    target = launches[0]
    match = re.findall(r"^E56 query PID=(\d+) evaluations=3 generator=(aios-[0-9A-F-]{36})$",
                       program, re.M)
    require(len(match) == 1 and "E51 ANE runtime PASS" in program, "missing query identity or numerical pass")
    pid, tag = match[0]
    expected = {"type": "launched", "name": "query", "pid": pid,
                "arguments": "--ane --scaled", "return-exit-status": "0"}
    require(all(target.get(k) == v for k, v in expected.items()), "query target mismatch")
    verify_events(hw, tag, 3)
    return pid, tag


def verify_events(hw, tag, count):
    require(count > 0 and re.fullmatch(r"aios-[0-9A-F-]{36}", tag), "invalid placement identity")
    nodes = hw.findall("./node")
    require(len(nodes) == 1, "expected one hardware table")
    node = nodes[0]
    schema = node.find("schema")
    require(schema is not None and schema.get("name") == "ane-hw-intervals", "wrong schema")
    cols = [c.findtext("mnemonic") for c in schema.findall("col")]
    objects = {e.get("id"): e for e in node.iter() if "id" in e.attrib}

    def resolve(e):
        if "ref" in e.attrib:
            value = objects.get(e.get("ref"))
            require(value is not None and value.tag == e.tag, "bad Instruments reference")
            return value
        return e

    events = []
    for row in node.findall("row"):
        require(len(row) == len(cols), "hardware row width")
        fields = {k: resolve(v) for k, v in zip(cols, row)}
        label = " ".join(fields["event-label"].get("fmt", "").split())
        if not label.startswith("generator: " + tag + " "):
            continue
        require(fields["channel-name"].text == "Apple Neural Engine" and
                fields["state"].text == "Active" and int(fields["duration"].text) > 0,
                "expected active Neural Engine interval")
        events.append((int(fields["start"].text), label.split(" ", 2)[2]))
    events.sort()
    require(len(events) == count+1 and len({s for s, _ in events}) == count+1 and
            re.fullmatch(r"Load(?:: .+)?", events[0][1]) and
            all(op == "Prediction" for _, op in events[1:]),
            "need a tagged load followed by the expected number of distinct tagged predictions")


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    pid, tag = verify((directory / "program.txt").read_text(),
                      ET.parse(directory / "toc.xml").getroot(),
                      ET.parse(directory / "hw.xml").getroot())
    print("E56 launched query PID", pid, "generator", tag, "exit 0")
    print("ane-hw-intervals SHA256", hashlib.sha256((directory / "hw.xml").read_bytes()).hexdigest())
    print("E56 placement PASS Apple Neural Engine active tagged load and 3 distinct tagged predictions")
