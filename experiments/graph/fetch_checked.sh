#!/usr/bin/env bash
# Additional Phase 2 checkpoint fixtures. Run from the repository root.
set -euo pipefail
cd "$(dirname "$0")/../.."
hf download microsoft/resnet-18 config.json preprocessor_config.json model.safetensors --revision 65a5785d9156231087c481e0c7dd33a5ff6f7e3e --local-dir models/graphs/resnet18
hf download google/mobilenet_v2_1.0_224 config.json preprocessor_config.json model.safetensors --revision 75e607b00aeae1297cc89d026a118bce012f5c5a --local-dir models/graphs/mobilev2
hf download facebook/convnextv2-atto-1k-224 config.json preprocessor_config.json model.safetensors --revision c7eab08296c3bca2631738322afc3d05373acc8f --local-dir models/graphs/convnextv2
hf download HuggingFaceTB/SmolLM2-135M config.json model.safetensors tokenizer.json --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --local-dir models/graphs/smollm2
hf download distilbert/distilbert-base-uncased-finetuned-sst-2-english config.json model.safetensors vocab.txt tokenizer_config.json --revision 714eb0fa89d2f80546fda750413ed43d93601a13 --local-dir models/graphs/sst2
hf download EleutherAI/pythia-70m config.json model.safetensors tokenizer.json --revision a39f36b100fe8a5377810d56c3f4789b9c53ac42 --local-dir models/graphs/pythia70m
shasum -a 256 -c experiments/graph/checked.sha256
