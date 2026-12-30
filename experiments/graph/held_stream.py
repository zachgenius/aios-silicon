"""E393 held stream schedule."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from held_run import main,stream


if __name__=="__main__":
    main(stream)
