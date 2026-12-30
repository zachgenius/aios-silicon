"""Package the original Qwen3 table, optional native worker and JSONL service."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from build_lexicon import publish
from matching import require
from order_pilot import groups
from panel import build
from reason import digest

HERE = Path(__file__).resolve().parent


def export(root, compiler, dest, labels):
    require(not any(dest.iterdir()), "destination must be empty")
    start = perf_counter()
    publish(root, dest / "answers.zip", labels)
    print("table_with_checks_and_export_ms", (perf_counter()-start)*1000)
    gpu = dest / "gpu"
    gpu.mkdir()
    with TemporaryDirectory(dir="build/capture") as scratch:
        stage = Path(scratch).resolve()
        build(root, compiler, stage)
        for f in stage.iterdir():
            if f.name in ("panel", "data.bin") or f.suffix in (".archive", ".metallib"):
                shutil.copyfile(f, gpu / f.name)
        (gpu / "panel").chmod(0o755)
    for name in ("matching", "lexicon", "program", "reason", "panel", "assignment_router", "order_service",
                 "context_factor", "context_router", "context_prepare"):
        shutil.copyfile(HERE / (name + ".py"), dest / (name + ".py"))
    (dest / "labels.json").write_text(json.dumps(labels)+"\n")
    files = {str(f.relative_to(dest)): digest(f) for f in sorted(dest.rglob("*")) if f.is_file()}
    (dest / "files.json").write_text(json.dumps(files, indent=2)+"\n")
    print("export", dest, "ms", (perf_counter()-start)*1000,
          "files", len(files), "payload_bytes", sum((dest/name).stat().st_size for name in files))


if __name__ == "__main__":
    root, compiler, dest = (Path(x).resolve() for x in sys.argv[1:4])
    labels = (json.loads(Path(sys.argv[4]).read_text()) if len(sys.argv) == 5 else
              sorted(w for _, q, _ in groups("test") for w in q.words))
    export(root, compiler, dest, labels)
