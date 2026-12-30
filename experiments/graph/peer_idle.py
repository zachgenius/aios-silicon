"""E403. Observe the GPU only while no benchmark worker is resident."""
from pathlib import Path
import sys
from time import sleep

sys.path.insert(0,str(Path(__file__).resolve().parent))
from held_run import snapshot

if __name__=="__main__":
    for i in range(4):
        if i:
            sleep(2)
        print("idle",snapshot())
    print("PASS observation only")
