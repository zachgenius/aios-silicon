"""Run the unmodified E391 protocol on the eight held prompts."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_time import main

if __name__=="__main__":
    main(held=True)
