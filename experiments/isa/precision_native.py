"""Compare the entire extracted main entries of the measured projection archives."""
from precision_build import native,TYPES,digest,folder,check
from review_attention import trace,one


def main():
    root=folder("precision")
    build=trace("precision-build")
    verify=trace("precision-verify")
    bodies={}
    for name in TYPES:
        for kind,key in (("Pack","activationFragments"),("Product","squareFragments")):
            raw=(root/(name+kind+".archive")).read_bytes()
            check(digest(raw)==one(verify,name+" "+key+" "),"verification archive")
        setup,body=native(raw)
        check(f"{name} setup {len(setup)} {digest(setup)} main {len(body)} {digest(body)}" in build,"main")
        bodies[name]=body
        if name!="copy":
            _,resident=native((root/(name+"Resident.archive")).read_bytes())
            offsets=[i for i in range(len(resident)-11) if resident[i]==207 and resident[i+10:i+12]==b"\x24\x01"]
            print(name,"repeated-input entry",len(resident),digest(resident),"matrix candidates",offsets)
            check(len(offsets)==16,"repeated arithmetic")
    check(bodies["fp32"]==bodies["copy"],"control")
    delta=[(i,x^y) for i,(x,y) in enumerate(zip(bodies["bf16"],bodies["fp16"],strict=True)) if x!=y]
    print("BF16 vs FP16 whole main entry offset and XOR",delta)
    check(delta==[(i,2) for i in range(708,900,12)],"native diff")
    print("PASS extracted entries, verified archive identities and matrix fields")


if __name__=="__main__":
    main()
