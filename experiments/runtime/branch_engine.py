"""Opt-in E508 scorer with the unchanged E499 service and generation worker."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

PIN = "e79340edbf2d3139f7bda228c5afddfb92efc06809b23860e762d322e18984dd"
SERVICE = "c306e4bcc1acefcbb29d8e1d6090f84d00dde2d94c1488dc252a0c672d1b1028"


def verify_file(path, expected):
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("unexpected artifact "+str(path))


def checked(root):
    verify_file(root/"index.json", PIN)
    for name, sha in json.loads((root/"index.json").read_text())["files"].items():
        verify_file(root/name, sha)
    return [root/"branches", "compact"]


def main(service, root):
    verify_file(service/"index.json", SERVICE)
    sys.path.insert(0, str(service))
    import engine
    from panel import packed
    from reason import worker
    engine.verify()
    command = checked(root)

    class BranchSession(engine.Session):
        def score(self, prompts, keys):
            if self.jobs % 64 == 0:
                self.close()
                self.gpu = self.stack.enter_context(worker(command))
                self.starts += 1
            self.jobs += 1
            return packed(self.gpu, prompts, keys)

    engine.Session = BranchSession
    engine.main()


if __name__ == "__main__":
    main(*(Path(x).resolve() for x in sys.argv[1:]))
