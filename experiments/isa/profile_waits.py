"""E142. Attribute wall time in E141, verifying every output byte."""
import subprocess
import numpy as np
from paired import compare,check


def profile(name):
    exe,count,a,b,aba=compare(name)
    p=subprocess.run([exe,"--profile"],input=(a+b)*14,capture_output=True,timeout=90)
    check(p.returncode==0 and p.stdout==aba[:len(aba)//3*2]*14,"profile output mismatch")
    lines=p.stderr.decode().splitlines()
    print(name,"ms wall scalar encode commit wait finish gpu")
    data=[]
    for line in lines:
        print(line)
        if line.startswith("profile "):
            data.append(list(map(float,line.split()[1:])))
    check(len(data)==28 and f"submissions={count*28} waits={count*28}" in lines[-1],"sample count")
    m=np.array(data[4:])
    check(m.shape==(24,7) and np.isfinite(m).all() and np.all(m>=0)
          and np.all(m[:,0]>=m[:,1:6].sum(axis=1)-1e-4),"phase accounting")
    print(name,"median ms",*np.median(m,axis=0))
    print(name,"median wait fraction",float(np.median(m[:,4]/m[:,0])))
    print("PASS",name,"28 exact results including four warmups")


if __name__=="__main__":
    for name in ("encoder","projection"):
        profile(name)
