"""E397. Link fork scheduling against the unchanged E390 image."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_build import verify_images,link,image


if __name__=="__main__":
    verify_images()
    for debug in (False,True):
        link(image("narrow"),scheduled=True,tile=True,sequence=True,step=True,
             fork=True,audit=debug,dump=debug)
    print("PASS native fork worker and separate snapshot worker")
