"""E361. Compile two-position speculative verification."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tile_build import main

if __name__=="__main__":
    main(feedback=True,feedback_width=2)
