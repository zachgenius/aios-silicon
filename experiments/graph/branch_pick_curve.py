"""E406. Repeat E405's exact shape and comparison schedule with the new selector."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_width_curve import main

if __name__=="__main__":
    main(parallel=True)
