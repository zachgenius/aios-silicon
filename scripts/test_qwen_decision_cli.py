"""Run real command-line contracts for E39/E40 on the target Mac."""
import subprocess

from qwen import check


def run(binary, *args, reject=False):
    result = subprocess.run([f"./build/{binary}", *args], capture_output=True, text=True)
    if reject:
        check(result.returncode == 1 and "failed:" in result.stderr, "expected clean rejection")
    else:
        check(result.returncode == 0, result.stderr)
        print(args, result.stdout.strip())
    return result.stdout.strip()


if __name__ == "__main__":
    exact = "qwen-reason"
    for args, answer in [
        ("15 7 4 12 10 5", "count=1 matches=00000008 00011"),
        ("0 1 2 3 4 5", "count=1 matches=00000001 00000"),
        ("495 99 99 99 99 99", "count=1 matches=80000000 11111"),
        ("16 1 2 3 4 5", "count=0 matches=00000000"),
        ("1 1 1 1 1 1", "count=5 matches=00010116 00001 00010 00100 01000 10000")
    ]:
        check(run(exact,"exact",*args.split()) == answer, "exact request drift")
    for args in ("496 1 2 3 4 5", "2 1 0 3 4 5", "1 1 2 3 4"):
        run(exact,"exact",*args.split(),reject=True)
    tools = "qwen-tools"
    for first, second, answer in [
        ("cut a fresh loaf of bread", "eat hot soup", "knife spoon"),
        ("slice a crusty loaf", "scoop up some broth", "knife spoon"),
        ("eat hot soup", "slice a crusty loaf", "spoon knife"),
    ]:
        all_modes = run(tools,"0",first,second)
        routed = run(tools,"--select","0",first,second)
        check(all_modes.splitlines()[-1] == "hybrid "+answer and
              routed.startswith("hybrid "+answer+" forwards="), "assignment drift")
    for args in (("4","first","second"), ("0","","second"), ("0","first","word "*200)):
        run(tools,*args,reject=True)
    print("CLI checks passed for eight requests and six rejections")
