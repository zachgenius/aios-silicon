"""Detect common local training commands. Never print arguments or stop another job."""
import re
import subprocess
import sys


def training(line):
    # Match the observed v9_train.py invocation and common script/launcher forms.
    fields=line.strip().split()
    if not fields:
        return False
    binary=fields[0].split("/")[-1]
    if binary in ("torchrun","mlx_lm.lora","deepspeed"):
        return True
    if not re.fullmatch(r"(python(w)?([0-9.]+)?|uv|accelerate)",binary):
        return False
    for arg in fields[1:]:
        if arg=="-c":
            break
        if arg in ("--train","train","finetune","mlx_lm.lora","torch.distributed.run"):
            return True
        if re.fullmatch(r"(?:\w+[_-])?(?:train|training|finetune|fine_tune)(?:[_-]\w+)?\.py",arg.split("/")[-1]):
            return True
        if arg.endswith(".py"):
            break
    return False


def idle_required():
    lines=subprocess.check_output(["ps","-axo","args="],text=True,errors="replace").splitlines()
    if not lines:
        raise RuntimeError("unable to check local jobs")
    if any(map(training,lines)):
        raise RuntimeError("training detected, deferring measurements")


if __name__=="__main__":
    if sys.argv[1:]==["--test"]:
        for command in (".venv/bin/python -u scripts/v9_train.py train","torchrun main.py",
                        "python3.12 train_model.py","python -m mlx_lm.lora --train"):
            if not training(command):
                raise ValueError(command)
        for command in ("ps -axo args=","python3 -B experiments/q4/bench.py",
                        "python -c print('train.py')","python scripts/v9_data.py"):
            if training(command):
                raise ValueError(command)
        print("training guard PASS")
    else:
        idle_required()
