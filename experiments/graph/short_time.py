"""Compare prompt capacities on identical E382 feedback."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from short_bench import verify,boundary,paired_requests

if __name__=="__main__":
    verify()
    keys=("chain","shared","tiled","default")
    boundary(keys,(1,2,3,4,5,6,7,8,9,15,16,17,32,33,64),4)
    paired_requests(keys)
    print("PASS width routing, both controls, paired requests and all warmups")
