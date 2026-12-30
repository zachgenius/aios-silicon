# AIOS compiler

Use trusted local definitions, checkpoints and packages. A package can contain native code. Hashes detect changes but the manifest is unsigned. Keep weights and packages private unless you have redistribution rights.

## Select a frontend

| Input | Host requirements | Output |
| --- | --- | --- |
| Original safetensors and supported Python definition | Python 3.11+ and NumPy | Reusable decoder graph or compiled CPU package |
| Captured graph and its original checkpoint | Python and NumPy | Recompile at the captured capacity for another target |
| Supported decoder checkpoint with default capture | PyTorch and Transformers | Portable decoder or target-specific program |
| Portable decoder package | Python and target build tools | Native Linux program, macOS Hypervisor guest or q35 image |
| ONNX graph, supported checkpoint or GGUF file with a sample | Appropriate format reader and capture dependencies | Fixed-shape CPU or Metal program on Apple silicon |

## Static capture

Use the [checkpoint walkthrough](../README.md#compile-a-local-checkpoint) to set `MODEL` and `DEFINITION`. The compiler reads a supported subset of Python source. Weights alone do not specify the forward computation. Choose unused output paths.

```sh
mkdir -p build
python3 -B aios capture "$MODEL" --definition "$DEFINITION" --capacity 512 -o build/model.json
python3 -B aios plan "$MODEL" --graph build/model.json --target q35-zmm --parallel --prefill-tile 32
python3 -B aios compile "$MODEL" --graph build/model.json --target q35-zmm \
  --parallel --prefill-tile 32 --machine --guest-text -o build/model.img
python3 -BS aios inspect build/model.img
```

The plan estimates memory before linking. Cross-host planning is supported. Link a q35 image on x86-64 Linux with the [UEFI toolchain](RELEASE.md#x86-64-ubuntu-2404). Use the [machine image guide](MACHINE_IMAGE.md) for text, raw IDs and search. These unsigned images are for disposable VMs only.

## CPU profiles and limits

Use a [target profile](../experiments/baremetal/targets/) or a TOML path with `--target`. Match the requested instructions to the execution CPU. The default is a portable package. The `m3-max` decoder uses the ARM64 CPU through the macOS Hypervisor.

| Profile | Usage |
| --- | --- |
| `linux`, `linux-zmm`, `linux-8g-zmm` | Native Linux. The zmm profiles require AVX-512F. |
| `q35`, `q35-wide`, `q35-zmm` | 3 GiB guests using baseline x86-64, AVX2 or AVX-512F respectively |
| `q35-large`, `q35-large-zmm`, `q35-8g-zmm` | Larger guests with 6 or 8 GiB of memory |

- Requests start with empty state. The default generation limit is eight tokens. Select 1–64 outputs with `--tokens` and optionally set a numeric stop ID with `--eos`.
- Prompt length in tokens plus output count minus one must fit within the compiled capacity. The default capacity is 512. Supported static full-attention graphs can use up to 8,192 positions, subject to model and memory limits.
- Set `--parallel` for interactive x86 machines. For static parallel graphs use `--prefill-tile` to choose a prompt batch width. Pass matching options to `plan` and `compile`. The plan reports the effective width for the selected target.
- For a single embedded request, use `--bootable` with `--ids` or `--prompt`. Use `--bootable --interactive` for a session with a separate weight disk or `--machine` for a single read-only disk.

Run `./aios compile --help` for additional scheduling and attention options.

## Install the optional capture tools

The tested capture host used Python 3.12 on Apple silicon with Xcode command line tools and Hypervisor access. Use a fresh environment. Linux linking uses the toolchain from the [rebuild guide](RELEASE.md#x86-64-ubuntu-2404).

```sh
python3.12 -m venv build/env
. build/env/bin/activate
python -m pip install --only-binary=:all: -r scripts/compiler-requirements.txt
./aios --help
```

Model imports are offline. Remote model code is disabled. Only the host needs the capture libraries. ONNX-only builds can use NumPy and ONNX alone. Linking and numeric decoder requests need Python 3.11+ and the target toolchain for linking. Host-side text requests additionally need tokenizers. A machine compiled with `--guest-text` can instead handle supported text inside the VM. Fixed graph I/O needs NumPy.

## Capture once and link on the destination

```sh
./aios compile models/graphs/pythia70m --capacity 32 -o build/portable.aios
python3 -S aios inspect build/portable.aios
python3 -S aios compile build/portable.aios --target m3-max -o build/apple.aios
python3 -S aios run build/apple.aios --ids 6471 --tokens 1
./aios run build/apple.aios "The capital of Italy is" --tokens 4
```

Copy a trusted portable directory intact to x86-64 Linux alongside the same source revision. From the checkout, run

```sh
python3 -S aios compile build/portable.aios --target linux -o build/host.aios
python3 -S aios run build/host.aios --ids 6471 --tokens 1
python3 -S aios compile build/portable.aios --target q35 --bootable \
  --ids 6471 --tokens 1 -o build/boot.aios
python3 -B experiments/baremetal/boot_test.py build/boot.aios/vm \
  build/boot.aios build/boot.aios/request.bin --cpu qemu64
```

## Fixed forward graphs on Mac

Create a sample NPZ with the model's input names, shapes and dtypes. The sample fixes the graph signature. The CLI removes the sample file before publishing the output directory. Use trusted, non-sensitive samples since tracing can specialize values.

```sh
./aios compile model.onnx --target m3-max --sample inputs.npz -o build/model.aios
./aios run build/model.aios --inputs inputs.npz --backend gpu -o build/output.npz

python -c 'import numpy as np; np.savez("build/ids.npz", input_ids=np.array([[1,2,3,4,5]], dtype=np.int64))'
./aios compile stories15M-q8_0.gguf --task causal-lm --sample build/ids.npz \
  --target m3-max -o build/stories.aios
./aios run build/stories.aios --inputs build/ids.npz --backend cpu -o build/scores.npz
```

The backend defaults to CPU. Read output names and shapes in manifest.json. Each invocation verifies package hashes and starts a new process. These commands measure neither steady-state throughput nor time to first token.

## Reproduce the checks

On the Mac use the activated compiler environment. The first command needs no checkpoint. The second compares a linked decoder against full-prefix execution with the exact source weights.

```sh
VM_STAGE=compiler-smoke scripts/trace.sh
VM_STAGE=compiler-check SOURCE_MODEL=models/graphs/pythia70m PACKAGE=build/apple.aios scripts/trace.sh
```

On Ubuntu with the VM dependencies, run `python3 -B scripts/test_cli.py --qemu` for a synthetic graph, Linux executable and boot differential without checkpoint files.

## ONNX differential checks

Run `python -B scripts/check_exchange.py` with the Mac environment active. This tests FP32 LayerNormalization with one output, optional bias and trailing-axis normalization, plus the different Softmax axis rules before and after opset 13. Supply `--models models/graphs` to include local MNIST and masked encoder fixtures. The tests compare every output with ONNX's reference evaluator or an independent NumPy calculation.
