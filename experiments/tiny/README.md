# CPU generation demo

From the repository root, run

```sh
experiments/tiny/run.sh
```

The first run fetches 1,062,767 bytes of model and tokenizer data into `models/tiny/`. The script checks SHA-256 on every invocation. The CPU decoder uses C++17 and the standard library. The setup script uses curl and shasum. A populated cache works offline.

The test reuses a single decoder for three consecutive requests. The demo then starts a new process and greedily generates up to 128 tokens. To repeat just the checks, run `build/tiny/tiny --check`.

For the checkpoint demo, run `scripts/demo.sh`. It checks the [packed weights](../pack/README.md) against the reference export before running `build/tiny/demo --packed --check` and `build/tiny/demo --packed`. The packed path reads exactly one raw FP32 image from `build/pack/weights.f32`.

## Fixture and scope

[Andrej Karpathy’s stories260K checkpoint and tok512 vocabulary](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K) provide a small Llama-style model with tied embeddings. [fetch.sh](fetch.sh) pins the revision and both file hashes. No weights are committed.

- The FP32 model has 260,032 learned parameters, five layers, width 64, eight query heads and four key/value heads. Each head has eight channels.
- The little-endian checkpoint loader accepts this exact shape. It skips the legacy rotary tables and computes rotations on the CPU.
- Requests enter as token IDs. The tokenizer file is used to decode output text. The experiment does not encode arbitrary prompt strings.
- Each call to `tiny::Decoder::step(id)` returns 512 logits. Up to 512 positions fit in the 655,360-byte KV cache. Reset restores the cursor to zero. The next request overwrites each active cache row before reading it. This tests logical isolation only and does not erase old memory.
- End markers 1 and 2 stop generation. The separate 128-token demo may end mid-sentence at its length limit.

## Reproduce the reference

[reference.c](reference.c) calls the forward pass and greedy selector of Karpathy’s [llama2.c at 350e04f](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c). The upstream source is used only to regenerate the traces. To compare the checked-in IDs after running the normal setup, run the following from the repository root.

```sh
set -e
curl -fLsS https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c -o build/tiny/run.c
echo "9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd  build/tiny/run.c" | shasum -a 256 -c -
clang -O2 -ffp-contract=off -Ibuild/tiny experiments/tiny/reference.c -o build/tiny/reference -lm
build/tiny/reference > build/tiny/reference.txt
diff -u experiments/tiny/expected.txt build/tiny/reference.txt
```

For the memory and undefined-behavior checks, use

```sh
clang++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all experiments/tiny/main.cpp -o build/tiny/tiny_checked
build/tiny/tiny_checked --check
```
