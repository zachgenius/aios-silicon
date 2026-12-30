"""Check every vocabulary score on the selected measured 4K + 64 workload."""
from pathlib import Path
import numpy as np
from attention_verify import SLICES,invoke,prompt,record,check,close,digest


def main():
    choice=int(Path("build/isa/attention-choice").read_text())
    check(choice in SLICES,"selection")
    n,k=4096,64
    data=record(prompt(n),k)
    print("selected",choice,"payload",digest(data))
    def scores(key):
        raw=invoke(key,1,"scores",data,[n])
        print("full vocabulary",key,len(raw),digest(raw))
        return np.frombuffer(raw,"<f4").reshape(k,151936)
    ref=scores(0)
    current=scores(choice)
    close(current,ref)
    check(np.array_equal(current.argmax(1),ref.argmax(1)),"argmax mismatch")
    print("IDs",current.argmax(1).tolist())
    print("PASS all 64 complete score rows and greedy IDs at 4K")


if __name__=="__main__":
    main()
