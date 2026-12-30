"""Reapply the same boundary and transcript checks to the compact image."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tile_link
import tile_validate

if __name__=="__main__":
    tile_link.main("compact",(4,))
    tile_validate.main("compact",(4,))
