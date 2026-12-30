"""E337. Keep the verified E336 image available as an independent control."""
from hybrid_original import main
from hybrid_schedule import schedule
from ir import Graph,check


def tests():
    g = Graph()
    x = g.input("x",(4,),"float32")
    a = g.point("mul",x,x)
    logits = g.point("add",x,a)
    b = g.point("sub",a,x)
    g.emit("guard",[x],(4,),"if(a[i]<0)bad(err);o[i]=a[i];")
    c = g.point("add",logits,b)
    check(schedule(g,[b,a],logits)[0]==[True,False,True,True,False],"non-prefix dependency")
    check(all(schedule(g,[b,c],logits)[0]),"logits required by later state")
    for roots in ([],[x],[a,a]):
        try:
            schedule(g,roots,logits)
        except ValueError:
            continue
        raise ValueError("accepted invalid state")
    print("PASS shared, non-prefix, error and logit dependencies and invalid state")


if __name__=="__main__":
    tests()
    main(replay=True,destination="planned")
