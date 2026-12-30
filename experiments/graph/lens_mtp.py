"""E360. Offline binding of the upstream prediction layer to a frozen target panel."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

from safetensors import safe_open
import torch

from hybrid_original import original,SOURCE
from lens_validate import EXE,ROOT,check
from lens_time import SERIAL,FOUR

REV = "f21059e52f235ad72b426001b6ae6f3973dd0596"
FILES = {
    "base_components.py":"1df6d057813ef895af038123ecaf5cf7637264695851f9b7ec6ca401b432bbc0",
    "mtp/model_definitions.py":"e486fe8bbc3923232c644ab8f61cbc23e8e3783bcd89d5f0c2d5272ed10bc46b",
}


def components(config):
    # Only import the two reviewed source files. No upstream package
    # initialization, install, plugin discovery or remote checkpoint code.
    with tempfile.TemporaryDirectory(dir="build/capture") as d:
        root = Path(d)/"speculators"/"models"
        (root/"mtp").mkdir(parents=True)
        for parent in (root.parent,root,root/"mtp"):
            (parent/"__init__.py").touch()
        for name,digest in FILES.items():
            raw = (Path("build/capture/lens-source")/Path(name).name).read_bytes()
            check(sha256(raw).hexdigest()==digest,"upstream digest "+name)
            (root/name).write_bytes(raw)
        check("speculators" not in sys.modules,"preloaded registry")
        sys.path.insert(0,str(Path(d).resolve()))
        try:
            from speculators.models.mtp.model_definitions import mtp_model_classes
            cls = mtp_model_classes[config.model_type]
            print("upstream",REV,FILES,"class",cls.first_layer_class.__name__)
            return cls
        finally:
            sys.path.pop(0)


def load_head(model):
    cfg = json.loads((SOURCE/"config.json").read_text())["text_config"]
    check(cfg["mtp_num_hidden_layers"]==1 and not cfg["mtp_use_dedicated_embeddings"],"MTP signature")
    cls = components(model.config)
    layer = cls.first_layer_class(model.config)
    rename = {"fc":"input_proj","pre_fc_norm_embedding":"token_layernorm",
              "pre_fc_norm_hidden":"hidden_layernorm","norm":"final_layernorm"}
    weights = {}
    file, = SOURCE.glob("model*.safetensors")
    with safe_open(file,framework="pt",device="cpu") as f:
        for key in f.keys():
            if not key.startswith("mtp."):
                continue
            name = key[4:]
            if name.startswith("layers.0."):
                target = name[len("layers.0."):]
            else:
                prefix,rest = name.split(".",1)
                target = rename[prefix]+"."+rest
            tensor = f.get_tensor(key)
            check(target not in weights and tensor.dtype==torch.bfloat16,"tensor type or alias")
            print(key,"->",target,list(tensor.shape))
            weights[target] = tensor.float()
    layer.load_state_dict(weights,strict=True)
    print("strict tensors",len(weights),"logical BF16 bytes",sum(2*t.numel() for t in weights.values()))
    return layer.eval(),cls.rotary_emb_class(model.config).eval()


def propose(model,layer,rotary,h,tokens,anchors,*,steps=3):
    # Base row i consumes target hidden i and confirmed token i+1.
    # Its first prediction is token i+2. Later steps use their own ID
    # and hidden output, never the target's next hidden state.
    n = h.shape[1]
    check(n==len(tokens) and all(0<=a<n for a in anchors),"alignment")
    a = torch.tensor(anchors)
    positions = torch.arange(n)
    permitted = torch.ones(n,n,dtype=torch.bool).tril()
    x = model.get_input_embeddings()(torch.tensor([tokens]))
    idx = a
    out = []
    check(steps in (1,3),"prediction depth")
    for step in range(steps):
        pos = positions.unsqueeze(0)
        mask = torch.zeros_like(permitted,dtype=h.dtype).masked_fill(~permitted,-torch.inf)
        values = layer(hidden_states=h,token_embeddings=x,position_ids=pos,
                       position_embeddings=rotary(h,pos),attention_mask=mask[None,None])
        v = values[:,idx]
        scores = model.get_output_embeddings()(v)
        check(torch.isfinite(scores).all().item(),"nonfinite")
        ids = scores.argmax(-1)
        out.append(ids[0])
        if step+1==steps:
            break
        h = torch.cat([h,v],dim=1)
        x = torch.cat([x,model.get_input_embeddings()(ids)],dim=1)
        # Each new branch sees exactly the same predecessors as its
        # parent plus itself. Siblings and future targets stay masked.
        eye = torch.eye(len(a),dtype=torch.bool)
        right = torch.zeros(len(positions),len(a),dtype=torch.bool)
        permitted = torch.cat([torch.cat([permitted,right],1),torch.cat([permitted[idx],eye],1)])
        idx = torch.arange(len(a))+len(positions)
        positions = torch.cat([positions,a+step+1])
    return torch.stack(out,1).tolist()


def score(y,offers):
    hist = [0]*4
    j = 1
    while j+3<len(y):
        k = 1
        for token in offers[j-1]:
            if token!=y[j+k-1]:
                break
            k+=1
        hist[k-1]+=1
        j+=k
    return hist,len(y)-j


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    raw = (ROOT/"panel.json").read_bytes()
    panel = json.loads(raw)
    check(len(panel["cases"])==10 and panel["host"]==sha256(EXE.read_bytes()).hexdigest(),"panel")
    print("panel",sha256(raw).hexdigest())
    model = original()
    layer,rotary = load_head(model)
    totals = []
    for c in panel["cases"]:
        x,y = c["ids"],c["goal"]
        seq = x+y[:-1]
        r = model(input_ids=torch.tensor([seq]),use_cache=False,output_hidden_states=True)
        check(r.logits.argmax(-1)[0,len(x)-1:].tolist()==y,"source")
        h = r.hidden_states[-1][:,:-1]
        anchors = list(range(len(x)-1,len(seq)-1))
        offers = propose(model,layer,rotary,h,seq[1:],anchors)
        for j in (0,11,27):
            i = anchors[j]
            # A separate target invocation has no access to the future.
            short = model(input_ids=torch.tensor([seq[:i+1]]),use_cache=False,output_hidden_states=True)
            check(int(short.logits[0,-1].argmax())==seq[i+1],"anchor")
            one = propose(model,layer,rotary,short.hidden_states[-1],seq[1:i+2],[i])
            check(one[0]==offers[j],"isolated prefix "+c["name"])
        hist,tail = score(y,offers)
        matches = [row[0]==v for row,v in zip(offers,y[1:],strict=True)]
        unseen = [j for j in range(1,len(y)) if y[j] not in x+y[:j]]
        new = sum(matches[j-1] for j in unseen)
        print(c["name"],"matches",sum(matches),"new",new,"of",len(unseen),"hist",hist,"tail",tail)
        totals.append([sum(matches),new,*hist,tail])
    for label,part in [("varied",totals[:8]),("repeated",totals[8:])]:
        hits,new,*hist,tail = map(sum,zip(*part))
        n = 32*len(part)
        check(sum(i*c for i,c in enumerate(hist,1))+tail==n,"coverage")
        cost = FOUR*sum(hist)+SERIAL*tail
        print(label,"hits",hits,"of",n,"novel",new,"groups",hist,"tail",tail,"mean",(n-tail)/sum(hist),
              "free ratio",n*SERIAL/cost,"2x budget ms/group",(n*SERIAL/2-cost)/sum(hist)/1e6)
    print("PASS 30 independent target prefixes and 90 recursive proposals. Offline reference only.")


if __name__=="__main__":
    main()
