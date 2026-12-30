"""Link separate timing and state-audit workers. Never replace the controls."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_replay import check,link
from sequence_paths import image
from match35_check import digest

PATHS=("chain","narrow")


def verify_images():
    a,b=map(image,PATHS)
    for name in ("step.inc","step.json","data.bin","tile.inc","graph.inc"):
        check((a/name).samefile(b/name),"different feedback dependency "+name)
    print("feedback",digest(a/"step.inc"),"data",digest(a/"data.bin"))


if __name__=="__main__":
    verify_images()
    for key in PATHS:
        root=image(key)
        print(key,"control",digest(root/"generate"),"dump",digest(root/"dump"))
        for audit in (False,True):
            link(root,scheduled=True,tile=True,sequence=True,step=True,audit=audit,phase=True)
