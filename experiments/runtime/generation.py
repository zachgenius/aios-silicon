"""Single-command text generation on the frozen Qwen3 Metal image."""
from select import select
import struct

from comparison import check


def prompt_ids(tokenizer, prompt, chat, count, prefix=False):
    check(type(prompt) is str and 0 < len(prompt) <= 16384, "prompt")
    check(type(count) is int and 1 <= count <= 64 and type(chat) is bool, "generation parameters")
    if chat:
        check("<|" not in prompt, "reserved markup")
        prompt = ("<|im_start|>user\n" + prompt + "<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    if prefix:
        check(chat, "answer prefix requires chat")
        prompt += "A:"
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    check(0 < len(ids) <= 4096 and all(i < 151669 for i in ids), "token bounds")
    return ids


def generate(proc, ids, count):
    proc.stdin.write(struct.pack(f"<II{len(ids)}I", len(ids), count, *ids))
    proc.stdin.flush()
    check(select([proc.stdout], [], [], 120)[0], "native timeout")
    fields = proc.stdout.readline(8192).split()
    check(len(fields) == 7+count and list(map(int, fields[:3])) == [len(ids), count, 1], "native header")
    return list(map(int, fields[7:]))


def result(t, ids):
    end = next((i for i, x in enumerate(ids) if x in (151645, 151643)), len(ids))
    check(all(0 <= i < 151936 for i in ids), "token range")
    return dict(status="unverified", text=t.decode(ids[:end], skip_special_tokens=False),
                ids=ids[:end], stop="eos" if end < len(ids) else "length", evaluated=len(ids))


def brief(question):
    return ("Give only a short answer, following the examples.\n"
            "Q: What is the capital of Japan?\nA: Tokyo\n"
            "Q: What is 8 plus 3?\nA: 11\n"
            "Q: What color is grass?\nA: green\n"
            f"Q: {question}\nA:")
