"""Panel order from E368 and E400. Balance the engine slot for every request."""
from itertools import permutations

SINGLE=("aios","default","f32","mlx")
GROUP=SINGLE[:3]
SHAPES=("6+1","6+59","32+1","32+33","64+1")
FORKS=("32/8/4","15/4/8","47/4/4","48/8/1")


def schedule(kind):
    if kind=="single":
        for r in range(4):
            rows=[(i+5*r)%18 for i in range(18)]
            if r%2:
                rows.reverse()
            for j in rows:
                for offset in (0,1,3,2):
                    yield r,j,SINGLE[(r+j+offset)%4]
    elif kind=="group":
        orders=list(permutations(GROUP))
        for width in (4,8):
            rows=[i for i in range(8) if int(FORKS[i%4].split("/")[1])==width]
            for r in range(6):
                for j in rows[r%4:]+rows[:r%4]:
                    for key in orders[(r+j)%6]:
                        yield r,j,key
    elif kind=="depth":
        # Paired one-level and full-depth requests on the very same prefix.
        for rows in ((0,4),(1,5,2,6)):
            for r,order in enumerate(permutations(GROUP)):
                for i in rows[r%len(rows):]+rows[:r%len(rows)]:
                    for m in order:
                        for j in ((i,i+8) if (r+i)%2 else (i+8,i)):
                            yield r,j,m
    else:
        raise ValueError("kind")
