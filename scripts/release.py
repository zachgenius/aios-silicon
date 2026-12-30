"""Make a reproducible source-only release from the committed tree, or verify a download."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile

NAME = "aios-silicon-0.13.0"
ARCHIVE = NAME + ".tar.gz"
ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DOCS = {
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "README.md",
    "SECURITY.md",
    "THIRD_PARTY.md",
    "docs/COMPILER.md",
    "docs/LICENSING.md",
    "docs/MACHINE_IMAGE.md",
    "docs/RELEASE.md",
    "experiments/pack/README.md",
    "experiments/tiny/README.md",
}
PUBLIC_DATA = {
    "experiments/ane/unseen.txt",
    "experiments/aot/8b.json",
    "experiments/aot/q4.json",
    "experiments/baremetal/digit_symbols.json",
    "experiments/baremetal/digits.json",
    "experiments/graph/SHA256SUMS",
    "experiments/graph/checked.sha256",
    "experiments/graph/context_more.txt",
    "experiments/graph/context_words.txt",
    "experiments/graph/fresh.txt",
    "experiments/graph/matching.txt",
    "experiments/graph/matching_fresh.txt",
    "experiments/graph/ordering.txt",
    "experiments/graph/phase2.txt",
    "experiments/graph/phase2_holdout.txt",
    "experiments/graph/step_fresh.txt",
    "experiments/graph/transfer.txt",
    "experiments/isa/layout_hashes.json",
    "experiments/qwen/SHA256SUMS",
    "experiments/qwen/kits.tsv",
    "experiments/qwen/layer_cases.tsv",
    "experiments/qwen/layers.json",
    "experiments/qwen/reserve.txt",
    "experiments/qwen/sensitivity.json",
    "experiments/qwen/sensitivity.tsv",
    "experiments/qwen/subsets.txt",
    "experiments/runtime/requests.jsonl",
    "experiments/tiny/expected.txt",
    "experiments/vm/fixtures/abstain.tsv",
    "experiments/vm/fixtures/ambiguity.tsv",
    "experiments/vm/fixtures/challenge.tsv",
    "experiments/vm/fixtures/choices.tsv",
    "experiments/vm/fixtures/holdout.tsv",
    "scripts/compiler-requirements.txt",
}
REQUIRED = PUBLIC_DOCS | {
    "LICENSE",
    "aios",
    "experiments/baremetal/attention.hpp",
    "experiments/baremetal/byte_bpe.hpp",
    "experiments/baremetal/codec_data.S",
    "experiments/baremetal/digit_symbols.json",
    "experiments/baremetal/digits.json",
    "experiments/baremetal/guest_text.cpp",
    "experiments/baremetal/machine_image.py",
    "experiments/baremetal/matrix_survey.cpp",
    "experiments/baremetal/native.sh",
    "experiments/baremetal/paired_positions.hpp",
    "experiments/baremetal/panel_trial.hpp",
    "experiments/baremetal/position_rate.cpp",
    "experiments/baremetal/position_trial.hpp",
    "experiments/baremetal/prefill.hpp",
    "experiments/baremetal/projection_replay.cpp",
    "experiments/baremetal/projection_survey.cpp",
    "experiments/baremetal/row_norm.hpp",
    "experiments/baremetal/row_trial.cpp",
    "experiments/baremetal/scale_peak.hpp",
    "experiments/baremetal/search_plan.py",
    "experiments/baremetal/search_service.h",
    "experiments/baremetal/serial.h",
    "experiments/baremetal/session_vm.py",
    "experiments/baremetal/shared_attention.hpp",
    "experiments/baremetal/targets/linux-8g-zmm.toml",
    "experiments/baremetal/targets/linux-zmm.toml",
    "experiments/baremetal/targets/q35-8g-zmm.toml",
    "experiments/baremetal/targets/q35-large-zmm.toml",
    "experiments/baremetal/targets/q35-large.toml",
    "experiments/baremetal/targets/q35-zmm.toml",
    "experiments/baremetal/team.hpp",
    "experiments/baremetal/test_byte_bpe.cpp",
    "experiments/baremetal/test_positions.py",
    "experiments/baremetal/test_project.py",
    "experiments/baremetal/test_weight_disk.py",
    "experiments/baremetal/text_tables.py",
    "experiments/baremetal/tile.hpp",
    "experiments/freestanding/axis_proof.py",
    "experiments/freestanding/cache_views.py",
    "experiments/freestanding/decoder_graph.py",
    "experiments/freestanding/guest.cpp",
    "experiments/freestanding/ingest.py",
    "experiments/freestanding/operator_contracts.py",
    "experiments/freestanding/projection_layout.py",
    "experiments/freestanding/prompt_tiles.py",
    "experiments/freestanding/selective.py",
    "experiments/freestanding/source_helpers.py",
    "experiments/freestanding/source_ops.py",
    "experiments/freestanding/source_reader.py",
    "experiments/freestanding/sparse_capture.py",
    "experiments/freestanding/sparse_ops.py",
    "scripts/check_archived_pair.py",
    "scripts/check_asm.py",
    "scripts/check_attention.py",
    "scripts/check_attention_kvm.py",
    "scripts/check_axis_products.py",
    "scripts/check_context.py",
    "scripts/check_context_recall.py",
    "scripts/check_feedback.py",
    "scripts/check_feedback_cost.py",
    "scripts/check_feedback_pair.py",
    "scripts/check_final_matrix.py",
    "scripts/check_head_views.py",
    "scripts/check_ingest.py",
    "scripts/check_intermediates.py",
    "scripts/check_joins.py",
    "scripts/check_long_cost.py",
    "scripts/check_long_pair.py",
    "scripts/check_machine.py",
    "scripts/check_matrix.py",
    "scripts/check_norm.py",
    "scripts/check_panels.py",
    "scripts/check_position_peer.py",
    "scripts/check_positions.py",
    "scripts/check_prefix_drift.py",
    "scripts/check_projection_survey.py",
    "scripts/check_projections.py",
    "scripts/check_reuse.py",
    "scripts/check_reuse_kvm.py",
    "scripts/check_routes.py",
    "scripts/check_rows.py",
    "scripts/check_scale.py",
    "scripts/check_scale_cost.py",
    "scripts/check_scale_scores.py",
    "scripts/check_sequence.py",
    "scripts/check_shared.py",
    "scripts/check_source_capture.py",
    "scripts/check_source_variants.py",
    "scripts/check_split.py",
    "scripts/check_stall.py",
    "scripts/check_static_kvm.py",
    "scripts/check_text_panel.py",
    "scripts/check_weight_visits.py",
    "scripts/compiler-requirements.txt",
    "scripts/make_mistral_fixture.py",
    "scripts/release.py",
    "scripts/runtime_rebuild.py",
    "scripts/test_decoder_graph.py",
    "scripts/test_guest_bpe.py",
    "scripts/test_guest_fixture.py",
    "scripts/test_guest_text.py",
    "scripts/test_machine.py",
    "scripts/test_operator_contracts.py",
    "scripts/test_public_tree.py",
    "scripts/test_scale.py",
    "scripts/test_search.py",
    "scripts/test_session_vm.py",
    "scripts/test_source_capture.py",
}
TEXT = {".md", ".txt", ".yml", ".gitignore", ".py", ".sh", ".c", ".cpp", ".mm", ".m",
        ".S", ".s", ".h", ".hpp", ".inc", ".metal", ".mil", ".asm", ".ld", ".json",
        ".jsonl", ".tsv", ".toml", ".plist", ".sha256"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(name, data):
    path = Path(name)
    require(re.fullmatch(r"[a-zA-Z0-9_./+-]+", name) and name == path.as_posix()
            and not path.is_absolute() and not {"..", ".git", "models", "build", "local"} & set(path.parts),
            f"unexpected path {name}")
    parts = {part.lower() for part in path.parts}
    require(not parts.intersection({"results", "research", "traces", "notebooks", "reports", "private"}),
            f"private material in {name}")
    if path.suffix.lower() in {".txt", ".tsv", ".json", ".jsonl", ".sha256"} or path.name=="SHA256SUMS":
        require(name in PUBLIC_DATA, f"unapproved data file in {name}")
    if path.suffix.lower()==".md" or "docs" in parts:
        require(name in PUBLIC_DOCS, f"unapproved documentation in {name}")
    require(path.suffix in TEXT or name == "aios" or path.name in {"LICENSE", "Makefile", "SHA256SUMS", ".gitignore"},
            f"unreviewed file type {name}")
    require(b"\x00" not in data and len(data) < 2**20, f"binary or oversized file {name}")
    data.decode("utf-8")
    require(not re.search(rb"/(?:Users|home)/[\w.-]+/|/private/var/folders/[a-z0-9]|"
                          rb"(?<![\d.])(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b|"
                          rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|"
                          rb"\b(?:gh[pousr]_|github_pat_|hf_|sk-proj-)[a-zA-Z0-9_-]{20,}", data),
            f"review possible private content in {name}")
    if name == "aios":
        require(('version="AIOS Silicon '+NAME.removeprefix("aios-silicon-")+'"').encode() in data,
                "CLI and source package version disagree")
    if name == "LICENSE":
        require(b"LicenseRef-ANCL-1.0" in data and b"Discussion draft" not in data, "wrong license")


def inventory(archive):
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar:
            prefix = NAME + "/"
            require(member.name.startswith(prefix) and member.isreg() and member.mode in (0o644, 0o755)
                    and member.size < 2**20, "unexpected archive entry")
            name = member.name[len(prefix):]
            require(name not in files, "duplicate file")
            data = tar.extractfile(member).read()
            check(name, data)
            files[name] = {"sha256": sha(data), "mode": oct(member.mode), "size": len(data)}
    require(REQUIRED <= files.keys(), "missing release files")
    return files


def build(out):
    rev = git("rev-parse", "HEAD").decode().strip()
    require(not git("status", "--porcelain"), "clean checkout required")
    source = git("archive", "--format=tar", rev)
    buf = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(source)) as src, gzip.GzipFile(
            fileobj=buf, mode="wb", mtime=0, filename="") as gz, tarfile.open(
            fileobj=gz, mode="w|", format=tarfile.USTAR_FORMAT) as dst:
        for m in src:
            if m.isdir():
                continue
            require(m.isreg(), "only regular source files supported")
            item = tarfile.TarInfo(NAME + "/" + m.name)
            item.size = m.size
            item.mode = 0o755 if m.mode & 0o111 else 0o644
            dst.addfile(item, src.extractfile(m))
    archive = buf.getvalue()
    files = inventory(archive)
    require(set(files) == set(git("ls-tree", "-r", "--name-only", "-z", rev).decode().split("\0")[:-1]),
            "source export differs from tracked inventory")
    for name, meta in files.items():
        require(sha((ROOT/name).read_bytes()) == meta["sha256"], f"checkout differs from export {name}")
    manifest = dict(release=NAME, revision=rev, license="LicenseRef-ANCL-1.0",
                    build="docs/RELEASE.md", archive=ARCHIVE, sha256=sha(archive), files=files)
    meta = (json.dumps(manifest, sort_keys=True, indent=2)+"\n").encode()
    out.mkdir(parents=True)
    (out/ARCHIVE).write_bytes(archive)
    (out/"manifest.json").write_bytes(meta)
    (out/"SHA256SUMS").write_text(f"{sha(archive)}  {ARCHIVE}\n{sha(meta)}  manifest.json\n")


def verify(out):
    archive = (out/ARCHIVE).read_bytes()
    meta = (out/"manifest.json").read_bytes()
    require((out/"SHA256SUMS").read_text() ==
            f"{sha(archive)}  {ARCHIVE}\n{sha(meta)}  manifest.json\n", "checksum mismatch")
    manifest = json.loads(meta)
    require(manifest["archive"] == ARCHIVE and manifest["release"] == NAME
            and manifest["license"] == "LicenseRef-ANCL-1.0" and manifest["sha256"] == sha(archive)
            and manifest["files"] == inventory(archive), "manifest mismatch")
    print("PASS", manifest["revision"], len(manifest["files"]), "files", sha(archive))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        build(args.directory)
    verify(args.directory)
