"""Exercise actual Metal requests. Run make qwen-reason-cli on the target Mac."""
import re
import subprocess

from qwen import check


def request(args, expected, packed=False):
    binary = "./build/qwen-reason" + ("-mixed" if packed else "")
    result = subprocess.run([binary, "solve", *args.split()], capture_output=True, text=True)
    if expected is None:
        check(result.returncode == 1 and "reason failed:" in result.stderr, "accepted invalid input")
        return
    match = re.fullmatch(r"answer=(\S+) verified=(\d) visits=(\d+) leaves=(\d+) forwards=(\d+)\n",
                         result.stdout)
    check(result.returncode == 0 and match, result.stderr or "bad CLI output")
    answer, verified, visits, leaves, steps = match.groups()
    check(answer == expected and int(verified) == (expected != "none"), "bad answer")
    check(0 <= int(leaves) <= int(visits) <= int(args.split()[1]), "visit cap")
    check((int(steps) > 0) == args.startswith(("neural", "hybrid")), "unexpected model work")
    print(binary, args, result.stdout.strip())


if __name__ == "__main__":
    request("pruned 16 15 7 4 12 10 5", "00011")
    request("neural 62 15 7 4 12 10 5", "00011")
    request("hybrid 62 15 7 4 12 10 5", "00011", True)
    request("symbolic 5 0 1 2 3 4 5", "00000")
    request("both 62 16 1 2 3 4 5", "none")
    request("reserve 4 15 1 2 3 4 5", "none")
    for cap in ("0", "63", "-2", "33333333333333", "2x"):
        request(f"neural {cap} 15 7 4 12 10 5", None)
    for bad in ("unknown 9 1 1 2 3 4 5", "neural 9 1 1 2 3 4", "pruned 9 1 1 2 3 4 100"):
        request(bad, None)
    print("CLI PASS valid=6 invalid=8")
