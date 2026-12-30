"""E407. Compare parallel selection with and without timestamps."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pick_meter_link import verify
from branch_meter_time import main


if __name__=="__main__":
    verify()
    main(parallel=True)
