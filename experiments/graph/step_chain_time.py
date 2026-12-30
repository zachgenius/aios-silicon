from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from step_time import verify,compare,mixed

if __name__=="__main__":
    verify()
    keys=("parallel","merged","chain","default")
    compare(keys,rounds=12)
    mixed(keys)
