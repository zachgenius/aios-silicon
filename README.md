# AIOS Silicon

**Compile an original model checkpoint into a bootable x86-64 image. Run inference and bounded search without a guest OS or an ML framework.**

[Quick start](#quick-start) · [Compile a checkpoint](#compile-a-local-checkpoint) · [Machine image guide](docs/MACHINE_IMAGE.md) · [Changelog](CHANGELOG.md) · [License](#license)

**Version 0.13.0** supports x86-64 guests in QEMU and KVM. One read-only disk holds the UEFI program, packed weights, tokenizer and optional search plan. After firmware exit, the guest can take a text prompt, generate tokens, verify candidate answers and return text. The host starts the VM and sends one request at a time. It does no per-token work.

**Physical boot is unverified.** The image assumes q35 virtual hardware. Use trusted inputs and disposable VMs. Keep these unsigned images off physical drives.

## Quick start

Run the commands from the repository root. Neither example requires you to supply a model.

### Boot a small x86 guest

On x86-64 Ubuntu 24.04, install the [VM build dependencies](docs/RELEASE.md#x86-64-ubuntu-2404), then run the synthetic fixture. QEMU emulates the CPU, so this test works without KVM or a checkpoint download.

```sh
python3 -B scripts/test_guest_fixture.py
```

Look for `PASS q35 guest text, symbolic search`. The test builds a 32-entry vocabulary, boots the image, compares text with raw token IDs and checks that the guest recovers after invalid requests.

### Try the CPU demo

On macOS or Linux, use Python 3.11+, a C++17 compiler, curl and shasum. The default compiler is clang++. Set `CXX=g++` to use GCC.

```sh
scripts/demo.sh
```

The first run downloads about 2 MB of [pinned TinyStories data](experiments/tiny/README.md#fixture-and-scope). It verifies the hashes, packs the training checkpoint and compares the packed weights byte for byte with an independent export. Expect `3 x 64 greedy IDs matched` and a story beginning “Once upon a time”. This demo runs a fixed-layout decoder directly on the host.

## Compile a local checkpoint

This example uses an x86-64 Linux host with KVM, AVX-512F, Python 3.11+, NumPy and the [VM build tools](docs/RELEASE.md#x86-64-ubuntu-2404). Set these two shell variables before running the commands.

- `MODEL` points to the [SmolLM2-360M directory](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/tree/f8027fd0eaeea54caa13c31d31b9fdc459c38b49) containing the original BF16 safetensors, `config.json` and `tokenizer.json`.
- `DEFINITION` points to the matching `modeling_llama.py` source file from Transformers 5.9.0.

The compiler needs both the weights and the definition of the forward pass. With `--definition`, the compiler reads the source statically without importing PyTorch or Transformers. Both session commands run with Python site packages disabled.

```sh
mkdir -p build
out=$(mktemp -d build/smollm2.XXXXXXXX)
python3 -B aios capture "$MODEL" --definition "$DEFINITION" --capacity 512 -o "$out/graph.json"
python3 -B aios compile "$MODEL" --graph "$out/graph.json" --target q35-zmm \
  --parallel --prefill-tile 32 --machine --guest-text \
  --search-plan experiments/baremetal/digit_symbols.json -o "$out/service.img"

printf '%s\n' 'The capital of Italy is' \
  | python3 -BS aios session "$out/service.img" --accel kvm --cores 4 --tokens 3
printf '%s\n' 'Choose three digits from 0, 1, 2.' \
  | python3 -BS aios session "$out/service.img" --accel kvm --cores 4 --goal 14
```

The first request returns `Rome. It` after a leading space. The second asks the guest to find three digits satisfying `2a + 4b + 8c = 14`. The [compiled plan](experiments/baremetal/digit_symbols.json) limits each digit to 0, 1 or 2. The model ranks the choices, and the guest checks each complete candidate and backtracks on failure. The response includes `"status": "verified"` and `"text": "111"`.

### Request limits

| Interface | Bound |
| --- | --- |
| `--guest-text` | 1–64 UTF-8 bytes per prompt with a [supported byte-level BPE tokenizer](docs/MACHINE_IMAGE.md#guest-text) |
| `--raw-ids` | Longer prompts within the compiled context. The example uses 512 positions. |
| Generation | Up to 64 output tokens per request, with EOS and cancellation |
| Search | Up to 64 visited edges. The guest reports `verified`, `unsat`, `cancelled` or `limit`. |
| Session | Up to 32 requests per boot. Each request starts with fresh model state. |

Omit `--search-plan` for generation alone. Without `--guest-text`, text sessions use a host tokenizer. The image contains the model weights, so check their redistribution terms before sharing it.

## Supported targets

The [compiler guide](docs/COMPILER.md) covers static source capture, portable packages, ONNX and GGUF imports, and CPU profiles. Static capture accepts a subset of decoder definitions. Default checkpoint capture uses PyTorch and Transformers on the build host.

| Target | Support |
| --- | --- |
| [x86-64](docs/MACHINE_IMAGE.md) | Linux executables and UEFI guests in QEMU or KVM. Guest text supports SmolLM2-360M and Granite 3.3 2B Base. |
| [Apple silicon CPU](experiments/freestanding/) | Freestanding ARM64 guest through the macOS Hypervisor framework |
| [Metal](experiments/qwen/) | Native GPU execution on Apple silicon |
| [Neural Engine](experiments/ane/) | Optional private macOS interfaces |
| [M5+ GPU Neural Accelerators](experiments/tensor/) | Experimental code awaiting hardware validation |

Pythia-70M support is experimental. Physical boot and discrete PC GPU execution are unverified.

<details>
<summary>Compile Qwen3 locally on Apple silicon</summary>

With the [compiler environment](docs/COMPILER.md) active and a trusted Qwen3 checkpoint in `models/qwen3`, run the following from the repository root. This example uses the default capture path and the macOS Hypervisor.

```sh
./aios compile models/qwen3 --target m3-max -o build/qwen3.aios
./aios run build/qwen3.aios "The capital of Italy is" --tokens 4
```

</details>

## Participate

See [contribution and test instructions](CONTRIBUTING.md) and [third-party materials](THIRD_PARTY.md). Model weights are downloaded separately and stay outside Git.

## License

[ANCL-1.0](LICENSE) is a custom source-available network copyleft license with a runtime exception. Commercial use is permitted for eligible users. Distributing covered code or providing remote access to modified software carries source obligations. Independent model weights and applications may stay proprietary. Section 3 excludes Anthropic and work on its behalf, with narrow permissions for processing independent users’ requests. [Examples and limits](docs/LICENSING.md)
