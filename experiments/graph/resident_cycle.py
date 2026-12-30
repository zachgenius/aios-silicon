"""An isolated process receives three delayed windows under each buffer policy."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from resident_hold import run

if __name__=="__main__":
    run("cycle")
