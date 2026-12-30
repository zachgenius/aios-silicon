"""E406. Each client runs in every slot for each case."""
MODES=("branch_pick","branch_width","default")


def schedule(rev):
    for r in range(3):
        for i in range(10):
            j=(i+3*r)%10
            order=[MODES[(m+r+j)%3] for m in range(3)]
            for m in order[::-1] if rev else order:
                yield r,j,m
