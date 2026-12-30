"""Build a fresh 512 + 256 prompt image without replacing the 256 control."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

root=Path(tempfile.mkdtemp(dir="build/isa",prefix="wide-")).resolve()/"image"
subprocess.run([sys.executable,"-B","experiments/graph/binding.py","models/qwen3",root,
                "--tile","512"],env=dict(os.environ,HF_HUB_OFFLINE="1"),check=True,timeout=480)
Path("build/isa/wide-candidate").write_text(str(root)+"\n")
