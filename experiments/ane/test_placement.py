"""Reject misattribution by mutating only in-memory copies of the local export."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from placement import require, verify


def exercise(directory):
    program=(directory / "program.txt").read_text()
    toc=ET.parse(directory / "toc.xml").getroot()
    hw=ET.parse(directory / "hw.xml").getroot()
    pid, tag=verify(program,toc,hw)
    checks=0

    def reject(p=program,t=toc,h=hw):
        nonlocal checks
        try:
            verify(p,t,h)
        except ValueError:
            checks+=1
            return
        raise AssertionError("accepted inconsistent evidence")

    reject(program.replace("PID="+pid, "PID=0"))
    reject(program.replace("E51 ANE runtime PASS", "incomplete"))
    reject(program.replace(tag,tag[:-1]+("1" if tag[-1]=="0" else "0")))
    reject(h=ET.fromstring(ET.tostring(hw).replace(b"ane-hw-intervals",b"os-signpost")))
    for row in ("load","prediction"):
        doc=ET.parse(directory / "hw.xml").getroot()
        node=doc.find("node")
        refs={e.get("id"):e for e in node.iter() if "id" in e.attrib}
        for item in node.findall("row"):
            label=item.find("formatted-label")
            if label.get("ref"):
                label=refs[label.get("ref")]
            text=label.get("fmt","")
            if tag in text and row in text.lower():
                node.remove(item)
                break
        else:
            raise AssertionError("missing expected row")
        reject(h=doc)
    for old,new in ((b"Apple Neural Engine",b"other device"),(b"Active",b"Idle")):
        reject(h=ET.fromstring(ET.tostring(hw).replace(old,new)))
    print("E56 review PASS original retained and",checks,"inconsistent captures rejected")


if __name__ == "__main__":
    exercise(Path(sys.argv[1]))
