"""E395. Use every launch order with the same job sequence as E394."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired_check import validated
from paired_review import launches
from prefix_run import run

if __name__=="__main__":
    validated()
    run(launches)
