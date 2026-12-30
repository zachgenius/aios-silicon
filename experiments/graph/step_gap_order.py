"""E408. Within a transcript, balance engine order and depth for each prefix."""
SHAPES=((8,1),(8,2),(8,3),(8,4),(8,7),(32,1),(32,2),(32,3),(32,4))
ENGINES=("aios","backend")


def schedule(rev):
    for i in (1,0) if rev else (0,1):
        for r in range(4):
            for j in range(len(SHAPES)):
                q=(j+2*r)%len(SHAPES)
                n,k=SHAPES[q]
                order=ENGINES[::-1] if (q+r+i+rev)%2 else ENGINES
                for m in order:
                    yield i,r,n,k,m
