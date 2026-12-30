"""Compile and audit the residency experiment without changing E390 or E391 executables."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_build import link,image,verify_images,check,digest
from phase_check import audit,audit_rows

if __name__=="__main__":
    verify_images()
    root=image("narrow")
    for phase,probe in ((False,False),(True,False),(True,True)):
        link(root,scheduled=True,tile=True,sequence=True,step=True,audit=probe,
             phase=phase,residency=True)
    rows=audit_rows()
    control=audit("narrow","base",rows)
    for hold in ("off","buffers","commands","both","queue","renew"):
        result=audit("narrow","timeline",rows,hold=hold)
        check(result==control,"changed state or logits "+hold)
    hashes={name:digest(root/name) for name in ("hold_phase","hold_generate","hold_phase_audit")}
    (root/"hold_verified.json").write_text(json.dumps(hashes,sort_keys=True)+"\n")
    print("verified",hashes)
    print("PASS all residency choices, exact state and scores, tokens, EOS, resets and limits")
