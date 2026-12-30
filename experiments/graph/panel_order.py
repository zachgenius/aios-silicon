"""E408 paired first and full depths. Swap ordering and rotate engine slots."""
ENGINES=("panel","branch_pick","backend")


def groups(rev):
    return ("fresh","fixed","held") if rev else ("held","fixed","fresh")


def depths(group):
    return {"held":(8,(4,)),"fixed":(2,(1,4)),"fresh":(4,(1,7))}[group]


def schedule(group,rev):
    n,ks=depths(group)
    for r in range(3):
        for i in range(n):
            j=(i+r)%n
            modes=[ENGINES[(j+r+s)%3] for s in range(3)]
            for m in modes[::-1] if rev else modes:
                for k in ks[::-1] if (j+r+rev)%2 else ks:
                    yield r,j,k,m
