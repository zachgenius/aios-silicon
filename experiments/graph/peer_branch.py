"""E403. Shared prefix with each engine choosing its own roots."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_time import main

if __name__=="__main__":
    main("group")
