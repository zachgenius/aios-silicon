"""One-copy comparison. Match exact prompts and balance order at each shape."""
MODES=("one","panel")
SHAPES={4:((4,1),(4,15),(15,8),(47,4)),8:((1,4),(4,4),(8,1),(8,7),(32,4),(56,1))}


def widths(rev):
    return (4,8) if rev else (8,4)


def schedule(b,rev):
    shapes=SHAPES[b]
    for r in range(4):
        for i in range(len(shapes)):
            n,k=shapes[(i+r)%len(shapes)]
            for j in (0,1):
                for mode in MODES[::-1] if (j+rev+r+(i+r)%len(shapes))%2 else MODES:
                    yield r,j,n,k,mode
