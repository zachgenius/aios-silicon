"""Cross worker identity with the amount of intervening generation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_switch import main


if __name__=="__main__":
    main(busy=True)
