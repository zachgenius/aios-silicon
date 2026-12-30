"""Check a completed VM probe, without granting permission to boot hardware."""
import re
import tomllib
from hardware import need, select, uart, validate


def report(log, arena=0):
    data = log.read_bytes()
    need(data.count(b"AIOS LOADER") == data.count(b"AIOS EXIT_OK") == data.count(b"AIOS MAP ") == 1
         and b"AIOS ERROR" not in data, "expected a single successful boot")
    frame = re.search(rb"AIOS LOADER\r\n.*?AIOS EXIT_OK\r\nAIOS CPU [a-z0-9 ]+\r\n"
                      rb"(?:AIOS PRIVATE (?P<mapped>\d+) (?P<tables>\d+)\r\n)?"
                      rb"(?:(?P<recovered>AIOS RECOVERED UD 6)\r\n)?"
                      rb"AIOS MAP (\d+) (\d+) (\d+)\r\nAIOS PROBE DONE\r\n\Z", data, re.S)
    need(frame, "missing final firmware map or incomplete probe")
    count, pages, largest = map(int, frame.groups()[-3:])
    private = None
    need(not frame["recovered"] or frame["mapped"], "trap outside private handoff")
    if frame["mapped"]:
        mapped, tables = int(frame["mapped"]), int(frame["tables"])
        need(1 <= mapped <= 0xffffffff and 4 <= tables <= 1 + 3*mapped, "private map counts")
        private = dict(mapped_pages=mapped, table_pages=tables)
    need(1 <= count <= 6553 and 0 < largest <= pages <= min(count*largest, 0xffffffff),
         "invalid descriptor or page counts")
    # Use only whole MiB of conventional memory. The firmware reserve still applies.
    profile = validate(tomllib.loads(uart(log, pages//256)))
    need(0 <= arena <= largest*4096, "model exceeds largest conventional descriptor")
    isa = select(profile, arena)
    blockers = ["No dedicated hardware recovery or console validation",
                "q35 UART, APIC topology and OVMF startup assumptions",
                "VirtIO port I/O only, no physical storage validation",
                "No physical power-cycle or machine-check recovery tests"]
    return dict(physical_blockers=blockers, trap_recovered=bool(frame["recovered"]), private_map=private, profile=profile, isa=isa, descriptors=count, conventional_pages=pages,
                largest_descriptor_pages=largest, arena_bytes=arena, physical_boot_enabled=False,
                scope="q35-probe-only")
