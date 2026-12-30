"""Regression checks on the first three autonomous images."""
from pathlib import Path
import json
import subprocess
import sys

from checked_replay import request
from ir import check

# Standalone CPU and GPU score-file hashes in the reviewed E439 trace,
# indexed by sample digest. These are controls, independent of lowering.
SCORES={
    "a5bc81ed6569aae32c0b9d0f82c5b6ee290280146401421da5fe6d5afd4865c5":
        "03b3b344cd23abf6ca388b59eef21e035f7afe55100f476faf69fc447c8bc719",
    "b8bb2f659c7f9445f61d2070f3e1433272591857e29d1fe93ec67f87c9a1f9ac":
        "c2e51bfbb5deb22b0245bb035b5d830d978eb8eabbc542a91ea4bcf29d50032f",
    "750ad01aedec4b61d725a66304fc70a0c16c2c8cd1182cd095a413797ae8c5c9":
        "e8217d213babd4a6f56f34035871b5401efe6b8386a7dad097319bedaba580be",
}


def review(root):
    report=json.loads((root/"verification.json").read_text())
    meta=json.loads((root/"manifest.json").read_text())
    check(meta["autonomous"] and report["autonomous"]["terminal_bytes_exact"],"missing replay audit")
    expected=SCORES[report["request_sha256"]]
    check(all(report["score_sha256"][d]==expected for d in ("cpu","gpu")),"E439 step drift")
    print("PASS E439 step digests",expected)
    vocab=meta["outputs"][0]["bytes"]//4
    cap=report["context"]
    for bad,msg in [(request(0,[0,1],cap),"request bounds"),
                    (request(0,[vocab],1),"token out of range"),
                    (request(1,[0],1,vocab),"request bounds"),
                    (request(2,[1],1),"request bounds"),
                    (request(0,[0],1)[:-1],"incomplete prompt")]:
        p=subprocess.run([(root/"run").resolve(),"replay"],input=bad,capture_output=True,cwd="/",timeout=60)
        check(p.returncode==1 and not p.stdout and p.stderr.splitlines()[-1:]==[msg.encode()],
              "invalid replay accepted or wrong failure")
    print("PASS excess positions, invalid token, EOS, stream and truncated prompt rejected")


if __name__=="__main__":
    review(Path(sys.argv[1]))
