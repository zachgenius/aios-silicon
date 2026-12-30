"""Compare E340 and the two four-row storage layouts in balanced order."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tile_compare import main

if __name__=="__main__":
    main(compact=True)
