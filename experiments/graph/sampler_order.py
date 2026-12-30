"""E407. Each engine occupies each slot once per prompt."""
MODES=("aios","backend","spare","default")


def schedule(rev,n=10):
    for r in range(4):
        for i in range(n):
            j=(i+3*r)%n
            order=[MODES[(m+r+j)%4] for m in range(4)]
            for m in order[::-1] if rev else order:
                yield r,j,m


def deep_order(b,rev):
    for r in range(4):
        for i in range(4):
            j=(i+r)%4
            modes=("aios","backend")
            depths=(1,64//b-1)
            for m in modes[::-1] if (r+j+rev)%2 else modes:
                for k in depths[::-1] if (r//2+j+rev)%2 else depths:
                    yield r,j,k,m
