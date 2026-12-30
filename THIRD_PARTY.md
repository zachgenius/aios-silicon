# Third-party materials

The project license applies to original AIOS Silicon material. Referenced software, checkpoints, tokenizers, firmware and documentation retain their own terms. Check upstream terms before downloading, using or redistributing them.

| Material | How it is used |
| --- | --- |
| [TinyLLMs stories260K](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K) by Andrej Karpathy | The demo fetches a pinned checkpoint, binary reference export and tokenizer. [The importer](experiments/pack/README.md) documents the supported formats. |
| [llama2.c](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb) | [Reference generation](experiments/tiny/README.md#reproduce-the-reference) uses upstream code downloaded separately. Reference token IDs are included. |
| [Qwen3](experiments/qwen/), [Pythia and SmolLM2](experiments/freestanding/) | Users provide the checkpoint and model definitions. The host capture environment can include PyTorch and Transformers. |
| [ggml](https://github.com/ggml-org/ggml), [llama.cpp](https://github.com/ggml-org/llama.cpp) and Splash | Optional comparisons. The [paired benchmark builder](experiments/graph/pair_build.py) fetches a pinned ggml archive and modifies its local build. |
| GNU-EFI, OVMF, SeaBIOS and QEMU | External build or VM dependencies. Review their licenses before distributing a linked image or packaging firmware. |
| Apple SDKs and system frameworks | External tools and runtime dependencies on macOS. The [ANE experiments](experiments/ane/) access private interfaces. |

The optional Neural Engine probes refer to the interfaces described in [maderix/ANE](https://github.com/maderix/ANE/blob/main/inmem_peak.m), the [Apple Neural Engine field guide](https://github.com/skyfallsin/apple-neural-engine-field-guide) and [Splash](https://github.com/incoai/splash/tree/9075511356aaa9e16cd5efcc52b75aff50b16e06). Private interfaces can change across operating system versions.

No model weights or compiled guest images are provided in this source snapshot. The project does not grant rights to third-party materials or trademarks.

The [project license](LICENSE) is an independent custom license. The [license guide](docs/LICENSING.md) describes its scope and design references.

## Release boundaries

The CPU demo uses a local compiler and the Python standard library. It fetches three upstream artifacts with pinned digests. The offline guest test uses NumPy on the build host and synthesizes every input. Ubuntu CI installs its compiler, headers, emulation and firmware from the runner’s OS packages. The release includes no linked firmware or system binaries. The versioned release manifest identifies the original source and build instructions.
