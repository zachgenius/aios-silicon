"""Measure the selected program against E375, E382 and llama.cpp from the same inputs."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from short_bench import verify,boundary,paired_requests,cases,trials,report


if __name__=="__main__":
    verify()
    keys=("parallel","chain","narrow","default")
    boundary(keys,(1,2,3,4,5,6,7,8,9,15,16,17,32,33,64),4)
    paired_requests(keys)
    report(trials(keys,cases()[6,59],4,True),keys,lambda n:"full6")
    print("PASS short-prompt comparison and full generation to capacity")
