"""Independently tag and count ANE hardware events on the real 4K request."""
import os
import tempfile
import uuid
import xml.etree.ElementTree as ET
from placement import verify_events
from ahead import GROUPED,PRODUCTS,EXE,Path,digest,np,packet,prompt,require,subprocess,snapshot

from straight import compile_host

IDS="e492c285e0e94869ee26e204b63526481c42d874081b0a74f58906ac20137737"


def main():
    require(os.environ.get("WITH_ANE")=="1","opt in")
    snapshot()
    root=Path(tempfile.mkdtemp(dir="build/ane",prefix="ahead-placement.")).resolve()
    print("local trace",root.name,"timed host",digest(EXE.read_bytes()))
    model=EXE.with_name("ahead.mil").read_text()
    tag="aios-"+str(uuid.uuid4()).upper()
    require(model.count("aios-silicon")==1,"generator")
    (root/"ahead.mil").write_text(model.replace("aios-silicon",tag))
    (root/"input").write_bytes(packet(prompt(4096),64,15))
    trace=root/"ahead.trace"
    def capture(*args):
        with (root/"capture.log").open("ab") as log:
            subprocess.run(["xcrun","xctrace",*args],stdout=log,stderr=log,check=True,timeout=120)

    # Drop the weight and archive links after launch. Keep raw exports local.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        image=Path(tmp)
        for p in EXE.parent.iterdir():
            if p.name=="data.bin" or p.suffix in (".metallib",".archive",".inc"):
                (image/p.name).hardlink_to(p)
        (image/"ahead.mil").hardlink_to(root/"ahead.mil")
        overrides=["-DAIOS_FANOUT"] if GROUPED else []
        compile_host(image,[*overrides,"-DAIOS_JOIN_KV","-DAIOS_AHEAD","-DAIOS_AHEAD_ONCE",
                            "-framework","QuartzCore","-framework","IOSurface"])
        capture("record","--no-prompt","--env","WITH_ANE=1","--env","AIOS_TILE=square",
                "--template","Core ML","--instrument","Neural Engine","--time-limit","25s",
                "--output",trace,"--target-stdin",root/"input","--target-stdout",root/"program.txt",
                "--launch","--",image/"window","generate")
    capture("export","--input",trace,"--toc","--output",root/"toc.xml")
    capture("export","--input",trace,"--xpath",'/trace-toc/run[@number="1"]/data/table[@schema="ane-hw-intervals"]',
            "--output",root/"hw.xml")
    program=(root/"program.txt").read_text().splitlines()
    require(sum(s.startswith("ahead 15 15 ") for s in program)==1 and
            f"schedule 1299 {1777-15*PRODUCTS} 0" in program,"projection routing")
    replies=[s for s in program if s.startswith("4096 ")]
    require(len(replies)==1,"one request")
    rows=replies[0].split()
    require(rows[:3]==["4096","64","17"] and digest(np.asarray(rows[7:],"<u4").tobytes())==IDS,"request")
    launches=ET.parse(root/"toc.xml").findall("./run[@number='1']/info/target/process")
    require(len(launches)==1 and all(launches[0].get(k)==v for k,v in {
        "name":"window","type":"launched","arguments":"generate","return-exit-status":"0"}.items()),"launch")
    hw=ET.parse(root/"hw.xml").getroot()
    verify_events(hw,tag,15)
    for bad_tag,n in ((tag,14),(tag,16),("aios-"+str(uuid.uuid4()).upper(),15)):
        try:
            verify_events(hw,bad_tag,n)
        except ValueError:
            continue
        raise ValueError("misattribution")
    print("ANE tag",tag,"hardware table",digest((root/"hw.xml").read_bytes()))
    print("PASS launched 4096+64, exact IDs, tagged load and 15 active ANE predictions, 3 negatives")


if __name__=="__main__":
    main()
