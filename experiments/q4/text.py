"""Plain printable ASCII frontend for the pinned GGUF byte-pair vocabulary."""
import json
from pathlib import Path
import re


class Text:
    def __init__(self):
        spec=json.loads(Path("build/q4/bpe.json").read_text())
        self.words=spec["tokens"]
        self.ids={s:i for i,s in enumerate(self.words)}
        self.rank={tuple(s.split(" ")):i for i,s in enumerate(spec["merges"])}
        visible=[i for i in range(256) if 33<=i<=126 or 161<=i<=172 or i>=174]
        hidden=[i for i in range(256) if i not in visible]
        self.bytes={chr(i):i for i in visible}
        self.bytes.update({chr(256+i):v for i,v in enumerate(hidden)})

    def encode(self,text):
        if not text or not text.isascii() or not text.isprintable() or len(text)>4096 or "<|" in text:
            raise ValueError("expected nonempty printable ASCII raw prompt up to 4096 bytes")
        ids=[]
        for piece in re.findall(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^a-zA-Z0-9]?[a-zA-Z]+|[0-9]| ?[^ a-zA-Z0-9]+| +(?!\S)| +",text):
            parts=list(piece.replace(" ","Ġ"))
            while len(parts)>1:
                rank,i=min((self.rank.get(pair,10**9),i) for i,pair in enumerate(zip(parts,parts[1:])))
                if rank==10**9:
                    break
                parts[i:i+2]=[parts[i]+parts[i+1]]
            ids.extend(self.ids[p] for p in parts)
        if self.decode(ids)!=text:
            raise ValueError("BPE round trip")
        return ids

    def decode(self,ids):
        data=bytearray()
        for i in ids:
            if i in (248044,248046):
                break
            for c in self.words[i]:
                if c in self.bytes:
                    data.append(self.bytes[c])
                else:
                    data.extend(c.encode())
        return data.decode(errors="replace")
