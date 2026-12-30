#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
revision=c1899de289a04d12100db370d81485cdf75e47ca
echo "E20 Qwen/Qwen3-0.6B revision=$revision"
for f in model.safetensors config.json generation_config.json tokenizer.json tokenizer_config.json LICENSE; do
    if [ ! -f "models/qwen3/$f" ]; then
        hf download Qwen/Qwen3-0.6B --revision "$revision" --local-dir models/qwen3 \
            model.safetensors config.json generation_config.json tokenizer.json tokenizer_config.json LICENSE >/dev/null
        break
    fi
done
(cd models/qwen3 && shasum -a 256 -c ../../experiments/qwen/SHA256SUMS)
