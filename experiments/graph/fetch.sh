#!/usr/bin/env bash
# Fetch only pinned checkpoint data, without running repository code.
set -euo pipefail
cd "$(dirname "$0")/../.."
experiments/qwen/fetch.sh
hf download hf-internal-testing/tiny-random-bert model.safetensors config.json onnx/model.onnx --revision f171d7baecaf37b5da5a3616d8833b9969753535 --local-dir models/graphs/text
hf download WinKawaks/vit-tiny-patch16-224 model.safetensors config.json --revision 77d1485af66b34d4ed0fe95dbb0c60c7496f950b --local-dir models/graphs/image
hf download ggml-org/models tinyllamas/stories15M-q8_0.gguf --revision 499bc8821c6b12b4e53c5bffcb21ec206f212d81 --local-dir models/graphs/gguf
hf download onnxmodelzoo/mnist-12 mnist-12.onnx --revision 1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5 --local-dir models/graphs/vision
shasum -a 256 -c experiments/graph/SHA256SUMS
