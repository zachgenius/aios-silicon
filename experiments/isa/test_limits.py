"""Test graph product limits without allocating model data."""
from backend import check,matrix
from ir import Graph


def shape(a,b):
    g=Graph()
    g.matmul(g.input("a",a,"float32"),g.input("b",b,"float32"))
    return matrix(g.calls[0])


if __name__=="__main__":
    check(shape((1,1024),(1024,2048))==(1,1024,2048,1,1,2048,0),"max extent")
    check(shape((8,3,1),(1,7))==(3,1,7,8,1,2,0),"shared rhs")
    for a,b,reason in [((1,2049),(2049,1),"packed extent"),
                       ((1,1024),(1024,2049),"packed extent"),
                       ((2,1,3,5),(1,4,5,7),"partial batch broadcast")]:
        try:
            shape(a,b)
        except ValueError as e:
            check(str(e)==reason,"wrong rejection")
        else:
            raise RuntimeError("shape should fail")
    print("PASS matrix extent, batch broadcast and rejection boundaries")
