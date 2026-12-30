# Offline weight packing

```sh
experiments/pack/run.sh
```

Run from the repository root with Python 3.9+, curl and shasum. The script fetches [the original stories260K.pt training checkpoint](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K) at a pinned revision. It verifies the SHA-256 digest, packs the model into `build/pack/weights.f32`, then checks every byte against the [existing inference fixture](../tiny/README.md). After the first run all inputs can be read offline.

The output is a 1,040,128-byte, little-endian FP32 image with no header. The 260,032 floats follow [tiny::Weights](../tiny/cpu.hpp) and the [Metal weight declaration](../decode/decode.metal). The model uses a tied output head. The image excludes training state, tokenizer and legacy rotary tables. Shader compilation is a separate step.

## Import only

```sh
python3 experiments/pack/pack.py build/pack/stories260K.pt build/pack/weights.f32
```

This command uses the Python standard library. It does not read the inference fixture. For the one audited PyTorch ZIP, the converter checks the entire archive digest before using its fixed mapping. It never unpickles a model or executes checkpoint code. Inspection with `pickletools.genops` showed that the token embedding and output share storage 0. Layer L uses storages 9L+1 through 9L+9, followed by the final norm in storage 46. The native layout instead groups each field across all layers. Storage 47 is a training scalar. Other PyTorch archives are rejected.

An optional `.safetensors` input must contain precisely the 47 parameters named by `layout()` with the declared shapes, contiguous row-major F32 data, and no separate output head. For example, the embedding is `tok_embeddings.weight` with shape [512, 64] and layer zero starts with `layers.0.attention.wq.weight` of shape [64, 64]. File order is arbitrary. The converter rejects missing or extra tensors, incompatible dtypes, incorrect extents and gaps. It assumes the same model semantics and rotary convention, with no support for sharding or other architectures. It does not translate Hugging Face parameter names.
