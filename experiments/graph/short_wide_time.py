"""Exercise all matrix capacities, with four-row work as an unchanged control."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from short_bench import verify,boundary

if __name__=="__main__":
    verify()
    keys=("tiled","narrow","spread","default")
    boundary(keys,(4,6,9,16,17,32,64),8)
    boundary(keys,(6,13,24,49),12)
    print("PASS paired matrix geometry comparisons")
